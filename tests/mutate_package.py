# -*- coding: utf-8 -*-
"""
mutate_package.py  --  「テスト一式が本当に効いているか」を、v0.2 の本体(stage2pmx/)を1箇所だけ壊して確かめる

    python3 tests/mutate_package.py --list
    python3 tests/mutate_package.py --run [ID ...]        # 省略時は全部。1つにつき run_tests_v2.sh --quick を1回(約1分)

やること: stage2pmx/ を作業場所(S2P_SCRATCH)へコピー → 1箇所を壊す(例: 面の頂点順を反転し忘れる / UV の V を反転し忘れる /
軸の入れ替えを忘れる / 材質モーフがアルファを 0 にしない / 隠したオブジェクトを除外しない / パス区切りを '\\' にしない)→
S2P_PKG でそのコピーを指して run_tests_v2.sh --quick を走らせる → 狙いのステップが NG になれば「検出できた」。
元の stage2pmx/ は一切変更しない。壊す場所の文字列が本体から見つからないとき(本体を書き換えた後)は SKIP と表示する。
標準の python3 だけで動く。終了コード: 見逃しがあれば 1。
"""

import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PKG = os.path.join(ROOT, "stage2pmx")
SCRATCH = os.environ.get("S2P_SCRATCH") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "s2p_scratch")
MUT_ROOT = os.path.join(SCRATCH, "s2p_v02_mut")

# (id, 説明, ファイル, 壊す前の文字列, 壊した後の文字列, NG になるはずのステップ(どれか1つでも NG なら検出))
MUTATIONS = [
    ("winding", "面の頂点順を反転し忘れる(面が裏向きになる)", "build.py", "rev = blk.tris[:, ::-1]", "rev = blk.tris",
     ["chk_test_stage", "chk_realistic"]),
    ("uv_flip", "UV の V を 1-v に反転し忘れる", "build.py", "uvo[:, 1] = 1.0 - blk.uv[:, 1]", "uvo[:, 1] = blk.uv[:, 1]",
     ["chk_test_stage", "diff_vs_v01"]),
    ("axes", "座標の軸の入れ替え(x,z,y)を忘れる", "build.py", "pos = (P[..., [0, 2, 1]] * scale)", "pos = (P[..., [0, 1, 2]] * scale)",
     ["chk_test_stage", "chk_realistic", "diff_vs_v01"]),
    ("normals", "法線の軸の入れ替えを忘れる", "build.py", "nrm = N[..., [0, 2, 1]]", "nrm = N[..., [0, 1, 2]]",
     ["chk_test_stage", "chk_realistic", "diff_vs_v01"]),
    ("morph_alpha", "「非表示」モーフがアルファを 0 にしない", "build.py", "diffuse=(1.0, 1.0, 1.0, 0.0),", "diffuse=(1.0, 1.0, 1.0, 1.0),",
     ["chk_test_stage", "chk_realistic"]),
    ("hidden", "隠したオブジェクトを除外しない", "collect.py", "if not ob.visible_get(view_layer=vl):", "if False:",
     ["chk_test_stage", "chk_realistic", "ui_operator"]),
    ("path_sep", "テクスチャのパス区切りを '\\' にしない", "build.py", 'return rel.replace("/", "\\\\")', "return rel",
     ["chk_test_stage", "chk_realistic"]),
    # --- レビュー指摘の反映(v0.2.1)で足した部分。ここを壊しても検出できるか ---
    ("bake_slot", "ベイク用メッシュで、材質スロットを並べ直したあとに面のスロット番号を戻し忘れる(スロット1以降の材質が真っ黒になる)", "bake.py",
     'me.polygons.foreach_set("material_index", np.clip(saved_idx, 0, len(slot_mats) - 1).astype(np.int32))', "pass",
     ["chk_rv_multislot"]),
    ("name_dedupe", "PMX の材質名の重複を解消しない", "build.py",
     "while nm in used_names:", "while False:",
     ["chk_rv_names", "chk_test_stage"]),
    ("image_protect", "元画像の実ファイル・出力先の別ファイルを守る判定を丸ごと外す(出力先が .blend と同じフォルダのとき元画像を壊す)", "images.py",
     "if k not in prot and not foreign:", "if True:",
     ["robust_cli"]),
    ("foreign_texture", "出力先の textures/ にある利用者の別のファイルを上書きする", "images.py",
     "foreign = os.path.exists(absp) and fname.lower() not in self.owned", "foreign = False",
     ["robust_cli"]),
    ("reserved_name", "テクスチャのファイル名で Windows の予約名(aux など)を避けない", "util.py",
     "    return avoid_reserved_name(base[:maxlen])", "    return base[:maxlen]",
     ["chk_rv_names"]),
    ("backup_pmx", "手直しされた PMX を退避せずに上書きする", "build.py",
     "if old != digest and prev_written.get(os.path.basename(path)) != old:", "if False:",
     ["robust_cli"]),
    ("stale_delete", "見覚えの無い古い PMX(<名前>_N.pmx)まで消す", "build.py",
     "if prev_written.get(fn) and prev_written.get(fn) == _sha256_file(p):", "if True:",
     ["robust_cli"]),
    ("instance_proxy", "コレクションインスタンスの中の「レンダー無効」の仮の形を入れてしまう", "collect.py",
     'if src is not None and (src.hide_render or not getattr(src, "visible_camera", True)) and src is not owner_ob:', "if False:",
     ["chk_rv_instances"]),
    ("glass_alpha", "Glass BSDF を半透明にせず不透明のままにする", "materials.py",
     'res["alpha"] = _alpha_const(GLASS_ALPHA)', 'res["alpha"] = _alpha_const(1.0)',
     ["chk_rv_glass"]),
    ("tiny_scale", "「大きさ0」の判定を絶対値(1e-12)に戻す(0.0001 倍の小さい形が落ちる)", "build.py",
     "good = (size > 0) & (np.abs(det) > EPS_DET_REL * size)", "good = np.abs(det) > 1e-12",
     ["chk_rv_scale"]),
    ("preview_axes", "プレビューで PMX の座標を Blender に戻すときの軸の入れ替えを忘れる(変換後の形が別の場所・向きに出る)", "preview.py",
     "pos = np.stack([pos_p[:, 0], pos_p[:, 2], pos_p[:, 1]], axis=1) / float(scale)", "pos = np.stack([pos_p[:, 0], pos_p[:, 1], pos_p[:, 2]], axis=1) / float(scale)",
     ["chk_preview_test_stage", "chk_preview_realistic"]),
    # --- 初見ステージ(神社・ライブ会場・教室)で見つかった問題の修正。ここを戻しても検出できるか ---
    ("linked_bake", "リンクした(読み取り専用の)材質を、使い捨ての複製に差し替えずにベイクする(全面が灰色の画像が『ベイクしました』になる)", "bake.py",
     'return getattr(m, "library", None) is not None or not bool(getattr(m, "is_editable", True))', "return False",
     ["chk_blind_shrine"]),
    ("emitter_body", "複製の発生元(エミッタ)の本体を、『インスタンサーを表示』オフでも入れてしまう", "collect.py",
     "if not is_inst and not opts.include_hidden and hides_own_body(owner_ob):", "if False:",
     ["chk_blind_shrine", "chk_blind_live"]),
    ("camera_ray", "レイの可視性『カメラ』オフの物(影だけ落とす旗など)を入れてしまう", "collect.py",
     'if not getattr(ob, "visible_camera", True):\n        return "camera_invisible"', 'if False:\n        return "camera_invisible"',
     ["chk_blind_live"]),
    ("flat_gamma", "単色を sRGB に直さず、Blender の数値のまま書く(既定を元に戻す)", "cli.py",
     "flat_srgb=not args.flat_linear,", "flat_srgb=False,",
     ["chk_test_stage", "chk_blind_shrine", "chk_blind_room"]),
    ("part_descend", "全部が1つのコレクション(Stage)の下にあるとき、下へ進まずに1パーツに潰す", "parts.py",
     "while depth < max_depth and len({tuple(p[:depth]) for p in path_of.values()}) < 2:", "while False:",
     ["chk_blind_live"]),
    ("metal_bake", "金属・透過を使う材質を Diffuse の色パスで焼くとき、暗くならない処置をしない(LED の枠が暗い画像になる)", "bake.py",
     'neutral = diffuse_path and bool(getattr(t.info, "dims_diffuse", False))', "neutral = False",
     ["chk_blind_live"]),
    ("preview_camera", "プレビューがシーンのカメラを使わず、いつも全体を斜め上から写す(部屋の中が写らない)", "preview.py",
     "cam = _scene_camera_view(bpy.context.scene, points)", "cam = None",
     ["chk_blind_shrine", "chk_blind_live", "chk_blind_room"]),
    ("strong_emission", "強い発光(照明パネル)の単色を、発光色ではなくベース色で書く", "materials.py",
     "if max(e) > 0.05 and (max(info.flat_color) < 0.15 or strength * max(e) >= 1.0):", "if max(e) > 0.05 and (max(info.flat_color) < 0.15):",
     ["chk_blind_room"]),
    ("preview_fail_fatal", "プレビューが失敗したら変換全体を失敗にしてしまう(失敗しても変換は成功のまま、の約束を破る)", "cli.py",
     '            notes.warn("プレビュー画像を作れませんでした(変換結果には影響ありません): %s" % exc)', '            raise',
     ["robust_cli"]),
    # --- 複雑ステージ(劇場・寄せ集め)で見つかった問題の修正。ここを戻しても検出できるか ---
    ("hair_curves", "ヘアカーブ(Curves)をメッシュにせず、黙って落とす(劇場の金の房・寄せ集めの苔が無くなる)", "collect.py",
     "    if hair_objs:\n        _convert_hair_objects(context, scene, hair_objs, need_bake, col, notes)", "    if False:\n        pass",
     ["chk_complex_theater", "chk_complex_kitbash"]),
    ("hair_radius5", "ヘアの太さを Blender 5.x の『スケール』入力に渡さない(半径1mの巨大な柱になる)", "collect.py",
     'if "Scale" in c2m.inputs:', "if False:",
     ["chk_complex_theater", "chk_complex_kitbash"]),
    ("holdout", "ホールドアウト(レンダーで穴になる板)を、灰色の板として入れてしまう", "collect.py",
     'if getattr(ob, "is_holdout", False):\n        return "holdout"', 'if False:\n        return "holdout"',
     ["chk_complex_theater"]),
    ("multi_collection", "2つのコレクションに入っている物を、片方だけレンダー無効でも除外してしまう", "collect.py",
     "if users and all(c.name in hide_render_colls for c in users):", "if any(c.name in hide_render_colls for c in ob.users_collection):",
     ["chk_complex_kitbash"]),
    ("exr_gamma", "EXR・16ビット画像を PNG にするとき、画面用の明るさ(sRGB)に直さない(暗くなる)", "images.py",
     'linear = name not in ("Non-Color", "Raw")', "linear = False",
     ["chk_complex_kitbash"]),
    ("no_shadow_flag", "オブジェクトの『影を落とさない』設定を、材質の地面影・セルフシャドウマップに反映しない", "build.py",
     'ground_shadow=not e["noshadow"],', "ground_shadow=True,",
     ["chk_complex_kitbash"]),
    ("same_name_link", "別ファイルからリンクした同名のオブジェクトを、1つのパーツにまとめてしまう", "collect.py",
     "self.owner_id = ref.name_full if ref is not None else owner", "self.owner_id = owner",
     ["chk_complex_kitbash"]),
    ("part_dominant", "束ね用の親(Empty)が頂点の大半を抱えていても、1つ下の階層へ割らない(会場全体が1パーツに潰れる。フェス会場 = --heavy で検出)", "parts.py",
     "if share <= DOMINANT_SHARE or len(ks) < 2 or top.name_full in own_geom_ids:", "if True:",
     ["chk_complex_festival"]),
]


def run_one(mid, desc, fname, old, new, expect):
    wd = os.path.join(MUT_ROOT, mid)
    if os.path.isdir(wd):
        shutil.rmtree(wd)
    os.makedirs(wd)
    pkg = os.path.join(wd, "stage2pmx")
    shutil.copytree(PKG, pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    path = os.path.join(pkg, fname)
    src = open(path, encoding="utf-8").read()
    if old not in src:
        return "SKIP", f"壊す場所が本体に見つからない({fname}: {old!r})。本体が書き換わったので mutate_package.py の定義を直してください"
    open(path, "w", encoding="utf-8").write(src.replace(old, new, 1))
    env = dict(os.environ, S2P_PKG=pkg, S2P_WORK=os.path.join(wd, "work"))
    cmd = ["zsh", os.path.join(HERE, "run_tests_v2.sh"), "--quick"]
    if any("festival" in e for e in expect):
        cmd.append("--heavy")        # フェス会場(2,500 オブジェクト)の判定で見つけるものだけ、重いステージも回す
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    sp = os.path.join(wd, "work", "results_summary.json")
    if not os.path.isfile(sp):
        return "ERR", "results_summary.json が出来ていない(run_tests_v2.sh が途中で落ちた?): " + r.stdout[-300:]
    steps = json.load(open(sp, encoding="utf-8"))["steps"]
    ng = set(s["name"] for s in steps if s["rc"] not in ("0", "SKIP"))
    for s in steps:      # 終了コードは 0 でも、判定 JSON に FAIL があればそのステップは NG
        g = s.get("grade", "-")
        if g.startswith("grade:") and os.path.isfile(g[6:]):
            try:
                d = json.load(open(g[6:], encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            if d.get("summary", {}).get("FAIL", 0) > 0 or d.get("failed", 0) > 0:
                ng.add(s["name"])
    ng = sorted(ng)
    hit = [e for e in expect if e in ng]
    return ("DETECTED" if hit else "MISSED"), f"NG になったステップ: {ng[:8]}(狙い {expect})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run", nargs="*", default=None)
    a = ap.parse_args()
    if a.list or a.run is None:
        for mid, desc, f, o, n, e in MUTATIONS:
            print(f"  {mid:<12} {desc}  [{f}]")
        return 0
    ids = a.run or [m[0] for m in MUTATIONS]
    bad = 0
    for m in MUTATIONS:
        if m[0] not in ids:
            continue
        st, msg = run_one(*m)
        print(f"[mutate][{st:<8}] {m[0]}: {m[1]}\n           {msg}")
        if st in ("MISSED", "ERR"):
            bad += 1
    print(f"[mutate] 見逃し/エラー {bad} 件")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
