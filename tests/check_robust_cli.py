# -*- coding: utf-8 -*-
"""
check_robust_cli.py  --  変換(cli.py)の「手荒な使い方」「異常系」「プレビュー」を、実際に Blender を何度も動かして確かめる

    python3 tests/check_robust_cli.py --blender <Blender> --pkg <stage2pmx> --scenes <scenes> --rvscenes <review scenes> \\
        --work <作業フォルダ> --grade <JSON> [--poison <tests/poison>]

確かめること(S = シナリオ):
  S01 書き込めない出力先(読み取り専用)   → 終了コード1・日本語の説明・Traceback を出さない・report を残さない
  S02 出力先が既存の「ファイル」             → 同上
  S03 出力先の textures が「ファイル」       → 同上
  S04 出力先が .blend と同じフォルダ        → 元の画像を上書きして壊さない(アルファ除去の書き出しは別名)。もう一度変換しても増えない
  S04b 出力先の textures/ にある別のファイル → 上書きしない(前回の変換が書いたものだけ上書き。チェックを挟んでも記録は引き継ぐ)
  S05 手直しされた PMX                      → 消さず <名前>.backup1.pmx に退避してから書く。そのあとの再変換では退避が増えない
  S06 分割 → 分割なし                        → 前回の変換が書いた古い <名前>_N.pmx だけを消す(指紋が一致するものだけ)
  S07 見覚えの無い PMX(<名前>_2.pmx)        → 消さずに知らせる
  S08 変換 → チェックだけ → 変換              → チェックが前回の記録(指紋)を引き継ぐので、退避が増えない
  S09 書き出し途中で止められた一時ファイル    → 次の変換で掃除される
  S10 プレビュー                            → 3枚できる・サイズ・report.json の previews / 時間切れ・頂点が多すぎるときも変換は成功(警告だけ・一時フォルダが残らない)/
                                              EEVEE が使えない想定(最初のエンジンが失敗)でも Workbench でできる / --no-preview で古い画像が消える /
                                              チェックだけでは作らない
  S11 PMX のファイル名                      → cp932 に無い文字(絵文字)・Windows の予約名(aux)・長すぎる出力先パス
標準の python3 だけで動く(Blender は subprocess)。終了コード: 0=OK, 1=NG
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def png_info(path):
    """PNG の (幅, 高さ, カラータイプ)。PNG でなければ None。カラータイプ 2=RGB / 6=RGBA"""
    try:
        with open(path, "rb") as f:
            head = f.read(33)
        if head[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        w, h = struct.unpack(">II", head[16:24])
        return w, h, head[25]
    except OSError:
        return None


class Grader:
    def __init__(self):
        self.items = []

    def check(self, cid, cond, ok_msg, ng_msg, level="FAIL"):
        self.items.append({"id": cid, "status": "PASS" if cond else level, "message": ok_msg if cond else ng_msg})
        return bool(cond)

    def info(self, cid, msg):
        self.items.append({"id": cid, "status": "INFO", "message": msg})

    def summary(self):
        return {k: sum(1 for i in self.items if i["status"] == k) for k in ("PASS", "FAIL", "WARN", "INFO")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blender", required=True)
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--rvscenes", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--grade", required=True)
    ap.add_argument("--poison", default=None)
    a = ap.parse_args()

    G = Grader()
    work = os.path.abspath(a.work)
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)
    ts_dir = os.path.join(a.scenes, "test_stage")
    ts = os.path.join(ts_dir, "test_stage.blend")
    cli = os.path.join(a.pkg, "cli.py")
    base_env = dict(os.environ)
    if a.poison:
        base_env["BLENDER_USER_SCRIPTS"] = a.poison
    # 本体の child_env と同じ: パッケージの親を PYTHONPATH に(--python-use-system-env と組)、site-packages を読まず、__pycache__ を書かない
    base_env["PYTHONPATH"] = os.path.dirname(os.path.abspath(a.pkg))
    base_env["PYTHONNOUSERSITE"] = "1"
    base_env["PYTHONDONTWRITEBYTECODE"] = "1"

    def run_cli(blend, out, *extra, env=None):
        e = dict(base_env)
        e.update(env or {})
        cmd = [a.blender, "-b", "--factory-startup", "--python-use-system-env", blend, "--python-exit-code", "1", "-P", cli, "--", "--out", out] + list(extra)
        r = subprocess.run(cmd, capture_output=True, text=True, env=e, errors="replace")
        return r.returncode, r.stdout + r.stderr

    def report(out):
        p = os.path.join(out, "report.json")
        return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None

    def pmxs(out):
        return sorted(f for f in os.listdir(out) if f.lower().endswith(".pmx")) if os.path.isdir(out) else []

    def temp_dirs():
        t = tempfile.gettempdir()
        return {d for d in os.listdir(t) if d.startswith("stage2pmx_")}

    tmp_before = temp_dirs()

    # ---- S01 書き込めない出力先 ------------------------------------------------------------------
    ro = os.path.join(work, "s01_ro")
    os.makedirs(ro)
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        G.info("S01", "root で動いているため、読み取り専用のテストは省略")
    else:
        os.chmod(ro, 0o555)
        try:
            rc, log = run_cli(ts, ro, "--no-preview")
        finally:
            os.chmod(ro, 0o755)
        G.check("S01.rc", rc == 1, "書き込めない出力先: 終了コード 1", "書き込めない出力先なのに終了コードが %d" % rc)
        G.check("S01.message", "書き込めません" in log, "日本語の説明が出る", "日本語の説明が無い: %s" % log[-300:])
        G.check("S01.no_traceback", "Traceback" not in log, "Traceback を出さない", "Traceback が出ている")
        G.check("S01.no_report", not os.path.exists(os.path.join(ro, "report.json")), "report.json を作らない", "report.json ができている")

    # ---- S02 出力先がファイル ----------------------------------------------------------------------
    f2 = os.path.join(work, "s02_file")
    open(f2, "w").write("x")
    rc, log = run_cli(ts, f2, "--no-preview")
    G.check("S02", rc == 1 and "作れません" in log and "Traceback" not in log, "出力先がファイル: 終了コード 1・日本語の説明・Traceback なし",
            "出力先がファイルのときの挙動が違う(rc=%d): %s" % (rc, log[-300:]))

    # ---- S03 textures がファイル --------------------------------------------------------------------
    o3 = os.path.join(work, "s03_texfile")
    os.makedirs(o3)
    open(os.path.join(o3, "textures"), "w").write("x")
    rc, log = run_cli(ts, o3, "--no-preview")
    G.check("S03", rc == 1 and "textures" in log and "Traceback" not in log and not pmxs(o3), "textures がファイル: 終了コード 1・日本語の説明・PMX を作らない",
            "textures がファイルのときの挙動が違う(rc=%d): %s" % (rc, log[-300:]))

    # ---- S04 出力先が .blend と同じフォルダ ------------------------------------------------------------
    sd = os.path.join(work, "s04_samedir")
    shutil.copytree(os.path.join(a.rvscenes, "rv_names"), sd)
    blend4 = os.path.join(sd, "rv_names.blend")
    orig = os.path.join(sd, "textures", "ok_alpha_unused.png")
    h0 = sha(orig)
    info0 = png_info(orig)
    rc, log = run_cli(blend4, sd, "--no-preview")
    rep = report(sd)
    G.check("S04.ok", rc == 0 and rep and rep["ok"], "出力先 = .blend のフォルダでも変換できる", "変換に失敗(rc=%d)" % rc)
    G.check("S04.orig_unchanged", sha(orig) == h0, "元の画像(textures/ok_alpha_unused.png)は変わっていない", "元の画像が上書きされた!")
    G.check("S04.orig_alpha_kept", png_info(orig) == info0 and info0 and info0[2] == 6, "元の画像は RGBA のまま", "元の画像のアルファが消えた: %s -> %s" % (info0, png_info(orig)))
    if rep:
        m = [x for x in rep["materials"] if x["pmx_name"] == "AlphaUnused"]
        tex = m[0]["texture"] if m else None
        G.check("S04.renamed", tex and tex != "textures/ok_alpha_unused.png", "アルファを取り除いた画像は別名で書かれた(%s)" % tex, "アルファ除去の画像が元と同じ名前になっている: %s" % tex)
        if tex:
            ii = png_info(os.path.join(sd, tex.replace("/", os.sep)))
            G.check("S04.noalpha", ii is not None and ii[2] == 2, "書き出した画像は RGB(アルファ無し)", "書き出した画像がアルファ付き/読めない: %s" % (ii,))
        G.check("S04.noted", any("別の名前" in x for x in rep["auto_fixed"]), "別名にしたことをレポートに書いている", "別名にしたことがレポートに無い")
    snap1 = {os.path.relpath(p, sd): sha(p) for p in glob.glob(os.path.join(sd, "**", "*"), recursive=True) if os.path.isfile(p)}
    rc2, log2 = run_cli(blend4, sd, "--no-preview")
    snap2 = {os.path.relpath(p, sd): sha(p) for p in glob.glob(os.path.join(sd, "**", "*"), recursive=True) if os.path.isfile(p)}
    G.check("S04.rerun_same", rc2 == 0 and set(snap1) == set(snap2), "もう一度変換してもファイルが増えない", "再変換でファイルが増減: %s" % sorted(set(snap1) ^ set(snap2))[:4])
    G.check("S04.orig_still", sha(orig) == h0, "再変換後も元の画像は変わっていない", "再変換で元の画像が変わった")

    # ---- S04b 出力先の textures/ に元からある別のファイル(利用者のもの)も上書きしない ------------------------------------
    o4b = os.path.join(work, "s04b_foreign")
    os.makedirs(os.path.join(o4b, "textures"))
    fpath = os.path.join(o4b, "textures", "T01_floor_basecolor.png")
    open(fpath, "wb").write(b"my own file, not a texture of the converter")
    hf = sha(fpath)
    rc, _ = run_cli(ts, o4b, "--no-preview")
    r4 = report(o4b)
    tex4 = [m["texture"] for m in r4["materials"] if m["pmx_name"] == "T01_floor"] if r4 else []
    G.check("S04b.foreign_kept", os.path.isfile(fpath) and sha(fpath) == hf, "出力先の textures/ に元からあった別のファイルは上書きされない", "出力先にあった別のファイルが上書きされた")
    G.check("S04b.renamed", bool(tex4) and tex4[0] and tex4[0] != "textures/T01_floor_basecolor.png" and os.path.isfile(os.path.join(o4b, tex4[0].replace("/", os.sep))),
            "画像は別の名前で書かれた(%s)" % (tex4,), "画像の名前が想定と違う: %s" % (tex4,))
    l1 = sorted(os.listdir(os.path.join(o4b, "textures")))
    rc, _ = run_cli(ts, o4b, "--no-preview")
    l2 = sorted(os.listdir(os.path.join(o4b, "textures")))
    G.check("S04b.rerun_same", l1 == l2 and sha(fpath) == hf, "もう一度変換してもファイルが増えない(前回書いたものは上書きしてよい)", "再変換でファイルが増減: %s" % sorted(set(l1) ^ set(l2))[:4])
    run_cli(ts, o4b, "--no-preview", "--check-only")
    rc, _ = run_cli(ts, o4b, "--no-preview")
    l3 = sorted(os.listdir(os.path.join(o4b, "textures")))
    G.check("S04b.check_between", l3 == l1, "チェックを挟んでも、前回書いた画像の記録を引き継ぐ(ファイルが増えない)", "チェックを挟むとファイルが増えた: %s" % sorted(set(l3) ^ set(l1))[:4])

    # ---- S05 手直しされた PMX ------------------------------------------------------------------------
    o5 = os.path.join(work, "s05_edited")
    rc, _ = run_cli(ts, o5, "--no-preview")
    p5 = os.path.join(o5, "test_stage.pmx")
    h_a = sha(p5) if os.path.isfile(p5) else None
    with open(p5, "ab") as f:
        f.write(b"\x00edited by hand")
    h_edit = sha(p5)
    rc, _ = run_cli(ts, o5, "--no-preview")
    bak = os.path.join(o5, "test_stage.backup1.pmx")
    G.check("S05.backup", os.path.isfile(bak) and sha(bak) == h_edit, "手直しされた PMX は消さずに test_stage.backup1.pmx に退避された", "手直しされた PMX が退避されていない/中身が違う")
    G.check("S05.rewritten", os.path.isfile(p5) and sha(p5) == h_a, "新しい PMX は元どおりの中身で書かれた(再現性)", "新しい PMX の中身が1回目と違う")
    r5 = report(o5)
    G.check("S05.warned", r5 and any("手直し" in w for w in r5["warnings"]), "退避したことをレポートに書いている", "退避したことが警告に出ていない")
    rc, _ = run_cli(ts, o5, "--no-preview")
    G.check("S05.no_more_backup", not os.path.exists(os.path.join(o5, "test_stage.backup2.pmx")) and sha(bak) == h_edit,
            "そのあとの再変換では退避が増えない", "再変換で退避が増えた")

    # ---- S06 分割 → 分割なし -------------------------------------------------------------------------
    o6 = os.path.join(work, "s06_split")
    rc, _ = run_cli(ts, o6, "--no-preview", "--split", "auto", "--split-max", "1000")
    n_split = len(pmxs(o6))
    G.check("S06.split", n_split >= 2, "分割すると PMX が複数できる(%d個)" % n_split, "分割されていない(%d個)" % n_split)
    rc, _ = run_cli(ts, o6, "--no-preview")
    G.check("S06.stale_removed", pmxs(o6) == ["test_stage.pmx"], "分割なしで変換し直すと、前回書いた古い分割ファイルだけが消える", "古い分割ファイルが残っている/消しすぎ: %s" % pmxs(o6))
    r6 = report(o6)
    G.check("S06.noted", r6 and any("古いPMX" in x for x in r6["auto_fixed"]), "消したことをレポートに書いている", "消したことがレポートに無い")

    # ---- S07 見覚えの無い PMX -------------------------------------------------------------------------
    o7 = os.path.join(work, "s07_unknown")
    os.makedirs(o7)
    unk = os.path.join(o7, "test_stage_2.pmx")
    with open(unk, "wb") as f:
        f.write(b"PMX " + b"handmade" * 8)
    hu = sha(unk)
    rc, _ = run_cli(ts, o7, "--no-preview")
    r7 = report(o7)
    G.check("S07.kept", os.path.isfile(unk) and sha(unk) == hu, "見覚えの無い test_stage_2.pmx は消されない", "見覚えの無い PMX が消された/変えられた")
    G.check("S07.warned", r7 and any("test_stage_2.pmx" in w for w in r7["warnings"]), "残していることを警告に書いている", "警告が出ていない")

    # ---- S08 変換 → チェックだけ → 変換 -----------------------------------------------------------------
    o8 = os.path.join(work, "s08_check")
    run_cli(ts, o8, "--no-preview")
    h8 = sha(os.path.join(o8, "test_stage.pmx"))
    run_cli(ts, o8, "--no-preview", "--check-only")
    rc_chk = report(o8)
    G.check("S08.check_report", rc_chk and rc_chk["mode"] == "check" and rc_chk.get("written_files", {}).get("test_stage.pmx") == h8,
            "チェックの report.json が、前回の PMX の指紋を引き継いでいる", "チェックの report.json に前回の指紋が無い: %s" % (rc_chk or {}).get("written_files"))
    run_cli(ts, o8, "--no-preview")
    G.check("S08.no_backup", not glob.glob(os.path.join(o8, "*.backup*.pmx")) and sha(os.path.join(o8, "test_stage.pmx")) == h8,
            "チェックを挟んだあとの再変換で、退避が増えない", "チェックを挟むと退避が増えた: %s" % glob.glob(os.path.join(o8, "*.backup*")))

    # ---- S09 一時ファイルの掃除 -------------------------------------------------------------------------
    o9 = os.path.join(work, "s09_partial")
    os.makedirs(o9)
    parts = ["test_stage.pmx.new", "test_stage.pmx.tmp123", "test_stage.pmx.new.tmp77"]
    for n in parts:
        open(os.path.join(o9, n), "wb").write(b"partial")
    run_cli(ts, o9, "--no-preview")
    G.check("S09", not any(os.path.exists(os.path.join(o9, n)) for n in parts) and pmxs(o9) == ["test_stage.pmx"],
            "書き出し途中の一時ファイルが次の変換で掃除された", "一時ファイルが残っている: %s" % os.listdir(o9))

    # ---- S10 プレビュー ---------------------------------------------------------------------------------
    names = ["プレビュー_変換前.png", "プレビュー_変換後.png", "プレビュー_比較.png"]
    o10 = os.path.join(work, "s10_preview")
    t0 = temp_dirs()
    rc, log = run_cli(ts, o10)
    r10 = report(o10)
    G.check("S10.ok", rc == 0 and r10 and r10["ok"], "プレビュー付きで変換できた", "プレビュー付きの変換に失敗(rc=%d): %s" % (rc, log[-300:]))
    sizes = [png_info(os.path.join(o10, n)) for n in names]
    G.check("S10.files", all(sizes), "プレビュー画像が3枚できた", "プレビュー画像が足りない: %s" % sorted(os.listdir(o10)))
    if all(sizes):
        G.check("S10.size_ba", sizes[0][:2] == (960, 540) and sizes[1][:2] == (960, 540), "変換前後の画像は 960x540", "変換前後の画像の大きさが違う: %s" % (sizes[:2],))
        G.check("S10.size_cmp", sizes[2][0] > 1900 and sizes[2][1] > 540, "比較画像は左右に並んでいる(%dx%d)" % sizes[2][:2], "比較画像の大きさが変: %s" % (sizes[2],))
    pv = (r10 or {}).get("previews", {})
    G.check("S10.report", all(pv.get(k) and os.path.isfile(pv[k]) for k in ("before", "after", "compare")) and pv.get("engine") in ("EEVEE", "WORKBENCH"),
            "report.json の previews に3枚のパスとエンジン(%s)がある" % pv.get("engine"), "report.json の previews が不完全: %s" % pv)
    G.check("S10.no_preview_warning", not any("プレビュー" in w for w in (r10 or {}).get("warnings", [])), "プレビューで警告が出ていない", "プレビューの警告が出ている: %s" % (r10 or {}).get("warnings"))
    G.check("S10.txt", "プレビュー_比較.png" in open(os.path.join(o10, "変換レポート.txt"), encoding="utf-8-sig").read(), "変換レポート.txt にプレビューの案内がある", "変換レポート.txt にプレビューの案内が無い")
    G.check("S10.temp_clean", temp_dirs() <= t0, "プレビューの一時フォルダが残っていない", "一時フォルダが残っている: %s" % sorted(temp_dirs() - t0))
    G.info("S10.engine", "プレビューのエンジン: %s" % pv.get("engine"))

    # 最初のエンジンが失敗する(EEVEE が使えない環境の想定)→ Workbench で作れる
    o10b = os.path.join(work, "s10_fallback")
    rc, log = run_cli(ts, o10b, env={"S2P_PREVIEW_ENGINES": "BOGUS,WORKBENCH"})
    r = report(o10b)
    pvb = (r or {}).get("previews", {})
    G.check("S10.fallback", rc == 0 and pvb.get("engine") == "WORKBENCH" and all(os.path.isfile(os.path.join(o10b, n)) for n in names),
            "最初のエンジンが失敗しても Workbench でプレビューができる", "フォールバックできない(rc=%d, previews=%s)" % (rc, pvb))
    G.check("S10.fallback_nowarn", r and not any("プレビュー" in w for w in r["warnings"]), "フォールバックで描けたときは警告を出さない", "フォールバックで描けたのに警告が出ている")

    # 時間切れ(全体の上限を極端に短くする)→ 変換は成功のまま・警告だけ・画像は無し・一時フォルダが残らない
    o10c = os.path.join(work, "s10_timeout")
    t1 = temp_dirs()
    rc, log = run_cli(ts, o10c, env={"S2P_PREVIEW_TIMEOUT_SEC": "0.5"})
    r = report(o10c)
    G.check("S10.timeout_ok", rc == 0 and r and r["ok"] is True and len(pmxs(o10c)) == 1, "プレビューが時間切れでも変換は成功のまま(終了コード 0・PMX あり)", "プレビューが時間切れで変換が失敗扱いになった(rc=%d)" % rc)
    G.check("S10.timeout_warn", r and any("プレビュー画像を作れませんでした" in w for w in r["warnings"]), "レポートに一言「作れませんでした」と出る", "時間切れの警告が出ていない: %s" % (r or {}).get("warnings"))
    G.check("S10.timeout_nopng", r and not any(os.path.exists(os.path.join(o10c, n)) for n in names) and not (r.get("previews") or {}).get("before"),
            "画像は作られず previews は null", "時間切れなのに画像/パスが残っている")
    G.check("S10.timeout_clean", temp_dirs() <= t1, "時間切れでも一時フォルダが残らない", "一時フォルダが残っている: %s" % sorted(temp_dirs() - t1))

    # 頂点が極端に多いステージはプレビューを省く(描く側のメモリが心配なため)。変換は成功のまま・警告だけ
    o10e = os.path.join(work, "s10_cap")
    rc, log = run_cli(ts, o10e, env={"S2P_PREVIEW_MAX_VERTICES": "100"})
    r = report(o10e)
    G.check("S10.cap", rc == 0 and r and r["ok"] and any("省略" in w for w in r["warnings"]) and not any(os.path.exists(os.path.join(o10e, n)) for n in names),
            "頂点が多すぎるときはプレビューを省き、変換は成功のまま警告だけ出る", "頂点数の上限の扱いが想定外(rc=%d): %s" % (rc, (r or {}).get("warnings")))

    # --no-preview で、前回の画像が消える
    rc, _ = run_cli(ts, o10, "--no-preview")
    r = report(o10)
    G.check("S10.no_preview_removes", not any(os.path.exists(os.path.join(o10, n)) for n in names) and not (r.get("previews") or {}).get("before"),
            "--no-preview で前回のプレビュー画像が消え、previews は null", "古いプレビュー画像が残っている")

    # チェックだけでは作らない
    o10d = os.path.join(work, "s10_check")
    rc, _ = run_cli(ts, o10d, "--check-only")
    G.check("S10.check_none", rc == 0 and not any(os.path.exists(os.path.join(o10d, n)) for n in names), "チェックだけではプレビューを作らない", "チェックだけなのにプレビューができた")

    # ---- S11 PMX のファイル名 --------------------------------------------------------------------------------
    o11 = os.path.join(work, "s11_name")
    rc, log = run_cli(ts, o11, "--no-preview", "--model-name", "テスト\U0001F600")
    r = report(o11)
    files = pmxs(o11)
    G.check("S11.emoji", rc == 0 and r and r["ok"] and len(files) == 1 and files[0].startswith("Stage_") and all(ord(c) < 128 for c in files[0]),
            "絵文字(cp932 に無い文字)のモデル名: PMX のファイル名は ASCII の名前(%s)になる" % (files,), "絵文字のモデル名のときの PMX ファイル名が想定と違う(rc=%d): %s" % (rc, files))
    G.check("S11.emoji_noted", r and any("扱えない文字" in x for x in r["auto_fixed"]), "ファイル名を変えたことをレポートに書いている", "ファイル名を変えたことがレポートに無い")
    o11b = os.path.join(work, "s11_aux")
    rc, log = run_cli(ts, o11b, "--no-preview", "--model-name", "aux")
    G.check("S11.reserved", rc == 0 and pmxs(o11b) == ["aux_.pmx"], "モデル名が Windows の予約名(aux)なら aux_.pmx になる", "予約名のときの PMX ファイル名が想定と違う: %s" % pmxs(o11b))
    deep = os.path.join(work, "d" * 60, "e" * 60, "f" * 60, "out")
    rc, log = run_cli(ts, deep, "--no-preview")
    r = report(deep)
    G.check("S11.long_path", rc == 0 and r and any("場所が長い" in w for w in r["warnings"]), "出力先のパスが長すぎるときに注意が出る", "長いパスの注意が出ていない(rc=%d)" % rc)

    # ---- 後始末の確認 -----------------------------------------------------------------------------------------
    G.check("S99.temp_clean", temp_dirs() <= tmp_before, "全シナリオのあと、一時フォルダ(stage2pmx_*)が残っていない", "一時フォルダが残っている: %s" % sorted(temp_dirs() - tmp_before))

    summ = G.summary()
    os.makedirs(os.path.dirname(os.path.abspath(a.grade)), exist_ok=True)
    json.dump({"suite": "check_robust_cli", "summary": summ, "items": G.items}, open(a.grade, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for i in G.items:
        if i["status"] in ("FAIL", "WARN"):
            print("  %s [%s] %s" % (i["status"], i["id"], i["message"]))
    print("[check_robust_cli] PASS=%d FAIL=%d WARN=%d INFO=%d" % (summ["PASS"], summ["FAIL"], summ["WARN"], summ["INFO"]))
    return 1 if summ["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
