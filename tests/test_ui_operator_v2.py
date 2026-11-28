# -*- coding: utf-8 -*-
"""
test_ui_operator_v2.py  --  サイドバーのボタン(bpy.ops.stage2pmx.convert / check)を、画面なしで直接呼ぶテスト(v0.2 用)

v0.1 の test_ui_operator.py を v0.2 に直したもの。cli.py を直接呼ぶ経路ではなく、実際のボタン操作の経路
(開いている .blend は変更せず、一時コピーを別プロセスの Blender で処理する)を通す。

確認すること:
    A. 出力フォルダを空のまま「PMXに変換」 → .blend と同じ場所の「<ファイル名>_PMX」に <名前>.pmx / textures / 変換レポート.txt / report.json
    B. 出力フォルダを指定 + オプション(隠したものも含める・ボーン/モーフ無し・ベイク無し)が反映される
    C. 「チェックだけする」 → PMX は作らず 診断レポート.txt と report.json(mode=check)
    D. .blend が未保存で出力フォルダも空 → CANCELLED(落ちない)
    E. 元の .blend が一切変わっていない(SHA256・更新日時・「変更あり」マーク)
    F. 一時フォルダ(stage2pmx_*)が残っていない
    G. 利用者の Blender 設定フォルダ(config / scripts)に何も書いていない
    H. この間 MMD Tools は一度も読み込まれていない(親プロセスの sys.modules / アドオン一覧)。子プロセスは
       BLENDER_USER_SCRIPTS の「毒入り mmd_tools」(tests/poison。import したら即エラー)で守られる(run_tests_v2.sh が設定する)

実行(Blender の中。--factory-startup):
    BLENDER_USER_SCRIPTS=tests/poison blender -b --factory-startup -P tests/test_ui_operator_v2.py -- <作業フォルダ> <test_stageのフォルダ>

終了コード: 0=OK, 1=NG
"""

import hashlib
import importlib
import json
import os
import shutil
import sys
import tempfile

import bpy

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_PARENT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_testlib as TL  # noqa: E402


def _args():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    if len(rest) < 2:
        raise SystemExit("引数: -- <作業フォルダ> <test_stageのフォルダ(test_stage.blend と textures/)>")
    return os.path.abspath(rest[0]), os.path.abspath(rest[1])


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def fingerprint():
    """開いているファイルの「メモリ上の中身」の指紋(版によらず使える)。

    オペレーターが、開いているファイルの中身(画像の参照先・オブジェクトの位置・メッシュ・材質・シーン設定)を
    書き換えていないかを調べる。scene.stage2pmx(このアドオン自身の設定。テストが意図して変える)だけは除く。
    bpy.data.is_dirty の代わりではなく、それに足す確認(後述: Blender 4.2 の画面なし実行では is_dirty が当てにならない)。
    """
    import numpy as np
    h = hashlib.sha256()

    def put(*xs):
        h.update(repr(xs).encode("utf-8"))

    def vec(v):
        try:
            return tuple(round(float(c), 6) for c in v)
        except TypeError:
            return round(float(v), 6)

    put("file", bpy.data.filepath)
    for cname in ("scenes", "objects", "meshes", "materials", "images", "node_groups", "collections", "cameras", "lights", "worlds", "libraries"):
        coll = getattr(bpy.data, cname, None)
        if coll is None:
            continue
        for idb in sorted(coll, key=lambda x: x.name):
            put(cname, idb.name, idb.users, getattr(idb, "filepath", None))
            if cname == "images":
                put("img", idb.source, tuple(idb.size), idb.packed_file is not None, idb.colorspace_settings.name)
            elif cname == "objects":
                put("obj", vec(idb.location), vec(idb.rotation_euler), vec(idb.scale), idb.hide_viewport, idb.hide_render,
                    idb.parent.name if idb.parent else None, idb.data.name if idb.data else None,
                    tuple(m.name for m in idb.modifiers), tuple(s.material.name if s.material else None for s in idb.material_slots))
            elif cname == "meshes":
                co = np.empty(len(idb.vertices) * 3, dtype=np.float32)
                idb.vertices.foreach_get("co", co)
                put("mesh", len(idb.vertices), len(idb.polygons), hashlib.sha256(co.tobytes()).hexdigest())
            elif cname == "materials":
                put("mat", vec(idb.diffuse_color))
                nt = getattr(idb, "node_tree", None)
                if nt is not None:
                    for n in sorted(nt.nodes, key=lambda n: n.name):
                        put("node", n.name, n.bl_idname, vec(n.location))
                        for sock in n.inputs:
                            dv = getattr(sock, "default_value", None)
                            if dv is not None:
                                put("in", sock.identifier, vec(dv) if not isinstance(dv, str) else dv)
                    put("links", tuple(sorted((l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier) for l in nt.links)))
            elif cname == "scenes":
                put("scene", idb.frame_current, idb.camera.name if idb.camera else None, idb.render.engine,
                    idb.render.resolution_x, idb.render.resolution_y, idb.unit_settings.scale_length,
                    tuple(sorted(k for k in idb.keys() if k != "stage2pmx")))
    return h.hexdigest()


def snapshot_dirs(paths):
    snap = {}
    for root in paths:
        if not root or not os.path.isdir(root):
            continue
        for dp, dn, fn in os.walk(root):
            for f in fn:
                p = os.path.join(dp, f)
                try:
                    st = os.stat(p)
                    snap[p] = (st.st_size, int(st.st_mtime))
                except OSError:
                    pass
    return snap


def stage2pmx_temp_dirs():
    t = tempfile.gettempdir()
    try:
        return {d for d in os.listdir(t) if d.startswith("stage2pmx_")}
    except OSError:
        return set()


def main():
    work, scene_dir = _args()
    R = TL.Results("test_ui_operator_v2")
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)

    # 利用者の設定フォルダの様子(後で変わっていないか)
    cfg_dirs = []
    for kind in ("CONFIG", "SCRIPTS", "EXTENSIONS"):
        try:
            cfg_dirs.append(bpy.utils.user_resource(kind))
        except Exception:  # noqa: BLE001
            pass
    cfg_before = snapshot_dirs(cfg_dirs)
    tmp_before = stage2pmx_temp_dirs()

    # アドオンを登録(インストールせず、ソースのまま)
    if _PKG_PARENT not in sys.path:
        sys.path.insert(0, _PKG_PARENT)
    s2p = importlib.import_module("stage2pmx")
    if not hasattr(bpy.types, "STAGE2PMX_OT_convert"):
        s2p.register()
    R.check("U00.registered", hasattr(bpy.types, "STAGE2PMX_OT_convert") and hasattr(bpy.types, "STAGE2PMX_OT_check"), "オペレーター convert / check が登録できた", "オペレーターが登録されていない")

    # --- 検証用 .blend を作業場所へ(画像ごとコピー) ---
    case_a = os.path.join(work, "case_a")
    os.makedirs(case_a)
    shutil.copy(os.path.join(scene_dir, "test_stage.blend"), os.path.join(case_a, "ui_test.blend"))
    shutil.copytree(os.path.join(scene_dir, "textures"), os.path.join(case_a, "textures"))
    blend_a = os.path.join(case_a, "ui_test.blend")
    h0, m0 = sha256(blend_a), os.path.getmtime(blend_a)

    # --- A: 出力フォルダ空(既定の場所) ---
    # 指紋が「何も見ていない」ものになっていないか(わざと書き換えたら変わるか)。見終わったら開き直して元に戻す
    bpy.ops.wm.open_mainfile(filepath=blend_a)
    fp_ref = fingerprint()
    R.check("UE.fp_stable", fingerprint() == fp_ref, "指紋は何もしなければ変わらない", "指紋が何もしていないのに変わる(判定が不安定)")
    bpy.data.objects[0].location.x += 0.5
    R.check("UE.fp_sees_object", fingerprint() != fp_ref, "オブジェクトを動かすと指紋が変わる(判定が効いている)", "オブジェクトを動かしても指紋が変わらない(判定が空振り)")
    bpy.data.objects[0].location.x -= 0.5
    img0 = next((i for i in bpy.data.images if i.filepath), None)
    if img0 is not None:
        keep_fp = img0.filepath
        img0.filepath = keep_fp + "_x"
        R.check("UE.fp_sees_image_path", fingerprint() != fp_ref, "画像の参照先を変えると指紋が変わる(判定が効いている)", "画像の参照先を変えても指紋が変わらない(判定が空振り)")
        img0.filepath = keep_fp

    bpy.ops.wm.open_mainfile(filepath=blend_a)
    fp0 = fingerprint()
    dirty0 = bool(bpy.data.is_dirty)     # Blender 4.2 の画面なし実行では、開いた直後から True のまま動かない(後述)
    st = bpy.context.scene.stage2pmx
    st.out_dir = ""
    if hasattr(st, "bake_size"):
        st.bake_size = 256
    result = bpy.ops.stage2pmx.convert()
    R.check("UA.finished", result == {"FINISHED"}, "変換オペレーターが FINISHED", f"変換オペレーターが FINISHED を返さなかった: {result}")
    out_a = os.path.join(case_a, "ui_test_PMX")
    pmx_a = os.path.join(out_a, "ui_test.pmx")
    R.check("UA.default_out_dir", os.path.isfile(pmx_a), f"既定の出力先 {os.path.basename(out_a)}/ui_test.pmx が出来た(元の名前でコピー名 work.pmx になっていない)",
            f"既定の出力先に ui_test.pmx が無い: {out_a} の中身 {sorted(os.listdir(out_a)) if os.path.isdir(out_a) else '(フォルダ無し)'}")
    for rel in ("変換レポート.txt", "report.json", "textures"):
        R.check(f"UA.has_{rel}", os.path.exists(os.path.join(out_a, rel)), f"{rel} がある", f"{rel} が無い")
    if os.path.isfile(os.path.join(out_a, "report.json")):
        rep = json.load(open(os.path.join(out_a, "report.json"), encoding="utf-8"))
        R.check("UA.report_ok", rep.get("ok") is True and rep.get("mode") == "convert" and rep.get("version") == "0.2.0",
                "report.json: ok / convert / 0.2.0", f"report.json の ok/mode/version が想定外: {rep.get('ok')} {rep.get('mode')} {rep.get('version')}")
        R.check("UA.model_name", rep.get("parts") is not None and not any("work" == os.path.splitext(os.path.basename(p))[0] for p in rep.get("pmx_files", [])),
                "PMX 名に一時コピーの名前(work)が漏れていない", "PMX 名が work.pmx になっている")
        pv = rep.get("previews", {})
        for k in ("before", "after", "compare"):
            pth = pv.get(k)
            R.check(f"UA.preview_{k}", bool(pth) and os.path.isfile(pth) and os.path.getsize(pth) > 0, f"プレビュー画像({k})がある(既定でオン)", f"プレビュー画像({k})が無い/空: {pth}")
        R.check("UA.run_id", bool(rep.get("run_id")), "report.json に run_id が入っている(古い結果との取り違え防止)", "report.json に run_id が無い")
        R.check("UA.summary_label", st.last_summary.startswith("前回の変換"), "パネルの前回の欄は「前回の変換」で始まる", f"前回の欄の表記が想定外: {st.last_summary!r}")
    if os.path.isfile(pmx_a):
        try:
            raw = TL.parse_pmx_raw(pmx_a)
            R.check("UA.pmx_valid", raw["eof_ok"] and raw["n_vertices"] > 0, f"PMX を末尾まで読めた(頂点{raw['n_vertices']})", "PMX の末尾が合わない/頂点が0")
        except Exception as exc:  # noqa: BLE001
            R.add("UA.pmx_valid", "FAIL", f"PMX を読めない: {exc}")
    R.check("UE.blend_unchanged_A", sha256(blend_a) == h0 and os.path.getmtime(blend_a) == m0, "元の .blend は変更されていない(ハッシュ・更新日時一致)", "元の .blend が変更された")
    R.check("UE.mem_unchanged_A", fingerprint() == fp0, "開いているファイルのメモリ上の中身(画像の参照先・位置・メッシュ・材質・シーン設定)は変換の前後で同じ", "変換のあとで、開いているファイルのメモリ上の中身が変わった")
    if not dirty0:
        R.check("UE.not_dirty_A", not bpy.data.is_dirty, "開いているファイルに「変更あり」が付いていない", "開いているファイルが変更扱いになった")
    else:
        # Blender 4.2 は、画面なし(-b)だと bpy.data.is_dirty が、開いた直後・保存し直した直後でも常に True(確認済み)で、
        # オペレーターのせいかどうか見分けられない。見分けられないものを PASS/FAIL にせず、代わりに上のメモリ上の指紋で確認した。
        # (画面付きの Blender では --gui の test_ui_gui.py が見る)
        R.add("UE.not_dirty_A", "INFO", f"この Blender({bpy.app.version_string})は画面なしだと is_dirty が開いた直後から True で見分けられない。代わりに UE.mem_unchanged_A(メモリ上の指紋)で確認")

    # --- B: 出力フォルダ指定 + オプション ---
    out_b = os.path.join(work, "case_b_out")
    st.out_dir = out_b
    st.include_hidden = True
    st.part_bones = False
    st.part_morphs = False
    if hasattr(st, "bake"):
        st.bake = False
    result = bpy.ops.stage2pmx.convert()
    R.check("UB.finished", result == {"FINISHED"}, "オプション指定の変換が FINISHED", f"オプション指定の変換が失敗: {result}")
    pmx_b = os.path.join(out_b, "ui_test.pmx")
    if os.path.isfile(pmx_b):
        raw = TL.parse_pmx_raw(pmx_b)
        names = [m["name"] for m in raw["materials"]]
        R.check("UB.include_hidden", any("T10_hidden_draft" in n for n in names) and any("T10b_monitor_off" in n for n in names),
                "「隠したものも含める」が効いている(下書きが出力された)", "「隠したものも含める」が効いていない")
        R.check("UB.no_part_bones", len(raw["bones"]) == 1 and len(raw["morphs"]) == 0, "ボーン/モーフ無しが効いている(ボーン1本・モーフ0)", f"ボーン/モーフ無しが効いていない: ボーン{len(raw['bones'])} モーフ{len(raw['morphs'])}")
        tex_baked = [t for t in raw["textures"] if "baked" in t.lower()]
        R.check("UB.no_bake", not tex_baked, "「ベイクしない」が効いている", f"ベイクしない設定なのにベイク画像がある: {tex_baked[:2]}")
        R.check("UB.root_frame", len(raw["display"]) >= 2 and raw["display"][0]["name"] == "Root" and raw["display"][1]["name"] == "表情", "ボーン/モーフ無しでも Root / 表情 の表示枠がある", "表示枠 Root / 表情 が無い")
    else:
        R.add("UB.pmx_exists", "FAIL", f"PMX が無い: {pmx_b}")
    R.check("UE.blend_unchanged_B", sha256(blend_a) == h0 and os.path.getmtime(blend_a) == m0, "元の .blend は変更されていない", "元の .blend が変更された(B)")

    # --- C: チェックだけする ---
    st.include_hidden = False
    st.part_bones = True
    st.part_morphs = True
    out_c = os.path.join(work, "case_c_out")
    st.out_dir = out_c
    result = bpy.ops.stage2pmx.check()
    R.check("UC.finished", result == {"FINISHED"}, "「チェックだけする」が FINISHED", f"チェックだけするが失敗: {result}")
    pmxs = [f for f in os.listdir(out_c) if f.lower().endswith(".pmx")] if os.path.isdir(out_c) else []
    R.check("UC.no_pmx", not pmxs, "チェックだけでは PMX を作らない", f"チェックだけなのに PMX が出来た: {pmxs}")
    R.check("UC.diag_report", os.path.isfile(os.path.join(out_c, "診断レポート.txt")), "診断レポート.txt がある", "診断レポート.txt が無い")
    if os.path.isfile(os.path.join(out_c, "report.json")):
        rep = json.load(open(os.path.join(out_c, "report.json"), encoding="utf-8"))
        R.check("UC.mode_check", rep.get("mode") == "check" and rep.get("ok") is True, "report.json は mode=check, ok=true", f"report.json の mode/ok が想定外: {rep.get('mode')} {rep.get('ok')}")
    else:
        R.add("UC.report_json", "FAIL", "チェックだけの report.json が無い")
    R.check("UE.blend_unchanged_C", sha256(blend_a) == h0 and os.path.getmtime(blend_a) == m0 and (not bpy.data.is_dirty or dirty0), "元の .blend は変更されていない(チェック後)" + ("" if not dirty0 else "(ファイルのハッシュ・更新日時。is_dirty はこの Blender では見分けられないので UE.mem_unchanged_C で見る)"), "チェックだけで元の .blend が変わった")
    R.check("UE.mem_unchanged_C", fingerprint() == fp0, "チェックのあとも、開いているファイルのメモリ上の中身は変わっていない(A・B・C を通して)", "チェックのあとで、開いているファイルのメモリ上の中身が変わった")
    R.check("UC.summary_label", st.last_summary.startswith("前回のチェック"), "チェックのあとの前回の欄は「前回のチェック」で始まる(PMX は作っていないので「成功」と見せない)", f"前回の欄の表記が想定外: {st.last_summary!r}")

    def call(op):
        """オペレーターを呼ぶ。背景実行では self.report({'ERROR'}) が RuntimeError になるので、その文面も返す。"""
        try:
            return op(), ""
        except RuntimeError as exc:
            return {"CANCELLED"}, str(exc)

    # --- K: 二重起動のガード(変換中にもう一度押しても、2本目は起動しない) ---
    out_k = os.path.join(work, "case_k_out")
    st.out_dir = out_k
    s2p._RUNNING["on"] = True
    try:
        result, msg = call(bpy.ops.stage2pmx.convert)
    finally:
        s2p._RUNNING["on"] = False
    R.check("UK.guard", result == {"CANCELLED"} and "すでに" in msg and not os.path.exists(out_k), "変換中にもう一度押すと『すでに変換中』で止まり、何も作らない", f"二重起動のガードが効いていない: {result} {msg!r} {os.path.exists(out_k)}")
    result, msg = call(bpy.ops.stage2pmx.convert)
    R.check("UK.recovers", result == {"FINISHED"} and not s2p._RUNNING["on"], "ガードを外したあとは普通に変換できる(フラグが残らない)", f"フラグが残った/変換できない: {result} {msg!r}")

    # --- I: 書き込めない出力先 → 日本語で止まる(子プロセスも一時フォルダも作らない) ---
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        R.add("UI.unwritable", "SKIP", "root では読み取り専用のテストができない")
    elif os.name == "nt":
        R.add("UI.unwritable", "SKIP", "Windows はフォルダの読み取り専用属性(chmod 0o555)では書き込みを止められないので省略")
    else:
        ro = os.path.join(work, "case_i_ro")
        os.makedirs(ro)
        os.chmod(ro, 0o555)
        st.out_dir = os.path.join(ro, "out")
        before = stage2pmx_temp_dirs()
        try:
            result, msg = call(bpy.ops.stage2pmx.convert)
        finally:
            os.chmod(ro, 0o755)
        R.check("UI.unwritable", result == {"CANCELLED"} and "出力フォルダ" in msg and stage2pmx_temp_dirs() <= before and not os.path.exists(os.path.join(ro, "out")),
                "書き込めない出力先は『出力フォルダを作れません』で止まり、一時フォルダを残さない", f"書き込めない出力先の扱いが想定外: {result} {msg!r}")

    # --- J: 変換に失敗したとき(textures がファイル)。古い report.json を今回の成功と取り違えず、ログを出力フォルダに残す ---
    out_j = os.path.join(work, "case_j_out")
    os.makedirs(out_j)
    open(os.path.join(out_j, "textures"), "w").write("not a folder")
    json.dump({"version": "0.2.0", "ok": True, "mode": "convert", "run_id": "old-run", "counts": {}, "parts": [], "manual": [], "warnings": [], "pmx_files": []},
              open(os.path.join(out_j, "report.json"), "w", encoding="utf-8"))
    st.out_dir = out_j
    result, msg = call(bpy.ops.stage2pmx.convert)
    R.check("UJ.failed", result != {"FINISHED"} and not st.last_ok, "変換に失敗したときは FINISHED にならず、前回の古い report.json(ok=true)を成功と取り違えない",
            f"失敗なのに成功扱い: {result} last_ok={st.last_ok}")
    logp = os.path.join(out_j, "変換ログ.txt")
    R.check("UJ.log_kept", os.path.isfile(logp) and "textures" in open(logp, encoding="utf-8", errors="replace").read(), "失敗のログが出力フォルダの『変換ログ.txt』に残る(一時フォルダは消えるので)", "変換ログ.txt が出力フォルダに残っていない")
    R.check("UJ.summary", "変換ログ.txt" in st.last_summary, "パネルの前回の欄に『変換ログ.txt を作者に渡してください』と出る", f"前回の欄: {st.last_summary!r}")

    # --- M: 前に残った一時フォルダの掃除(1日以上前のものだけ) ---
    old_tmp = os.path.join(tempfile.gettempdir(), "stage2pmx_old_test_dir")
    new_tmp = os.path.join(tempfile.gettempdir(), "stage2pmx_fresh_test_dir")
    os.makedirs(old_tmp, exist_ok=True)
    os.makedirs(new_tmp, exist_ok=True)
    two_days = __import__("time").time() - 2 * 24 * 3600
    os.utime(old_tmp, (two_days, two_days))
    st.out_dir = os.path.join(work, "case_m_out")
    result, msg = call(bpy.ops.stage2pmx.convert)
    R.check("UM.sweep_old", not os.path.exists(old_tmp), "1日以上前に残った一時フォルダ(stage2pmx_*)は、次の変換で掃除される", "古い一時フォルダが残っている")
    R.check("UM.keep_fresh", os.path.isdir(new_tmp), "新しい一時フォルダは消さない(別の実行中かもしれない)", "新しい一時フォルダまで消した")
    shutil.rmtree(new_tmp, ignore_errors=True)
    shutil.rmtree(old_tmp, ignore_errors=True)

    # --- D: 未保存の .blend + 出力フォルダ空 → CANCELLED ---
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.stage2pmx.out_dir = ""
    try:
        result = bpy.ops.stage2pmx.convert()
        R.check("UD.cancelled", result == {"CANCELLED"}, "未保存で出力先も無い時は CANCELLED(落ちない)", f"未保存の時の結果が想定外: {result}")
    except RuntimeError as exc:
        # オペレーターが self.report({'ERROR'}) を出すと、背景実行では RuntimeError になる。落ちずにエラーとして伝わっていれば良い
        R.add("UD.cancelled", "PASS", f"未保存で出力先も無い時はエラーを返して止まる(落ちない): {str(exc)[:80]}")

    # --- F/G/H: 後始末・設定フォルダ・MMD Tools ---
    leftovers = sorted(stage2pmx_temp_dirs() - tmp_before)
    R.check("UF.no_temp_left", not leftovers, "一時フォルダ(stage2pmx_*)が残っていない", f"一時フォルダが残っている: {leftovers[:3]}")
    cfg_after = snapshot_dirs(cfg_dirs)
    changed = sorted(p for p in set(cfg_before) | set(cfg_after) if cfg_before.get(p) != cfg_after.get(p))
    R.check("UG.config_untouched", not changed, "利用者の Blender 設定フォルダ(config/scripts)は変更されていない", f"設定フォルダが変更された: {changed[:4]}")
    mm = [k for k in sys.modules if k == "mmd_tools" or k.startswith("mmd_tools.")]
    addons = [k for k in bpy.context.preferences.addons.keys() if "mmd_tools" in k]
    R.check("UH.no_mmd_tools", not mm and not addons, "親プロセスで MMD Tools は読み込まれていない", f"MMD Tools が読み込まれている: {mm[:2]} {addons[:2]}")

    R.print_report(show=("FAIL", "WARN", "PASS"))
    R.save(os.path.join(work, "ui_grade.json"))
    s = R.summary()
    print(f"[test_ui_operator_v2] {'ALL OK' if not s['FAIL'] else 'FAILED'}  PASS={s['PASS']} FAIL={s['FAIL']}")
    return 1 if s["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
