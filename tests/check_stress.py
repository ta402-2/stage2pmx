# -*- coding: utf-8 -*-
"""
check_stress.py  --  make_stress_stage.py のステージ(オブジェクトが多く、ベイクが多い)の変換結果の判定

    blender -b --factory-startup -P tests/check_stress.py -- --out-dir <変換の出力> --blend <元の.blend> --manifest <stress_bake.manifest.json>
            --grade <JSON> [--budget] [--max-sec 50]

  通常(既定): ベイクが必要な (オブジェクト × 材質) を全部焼いて、時間が max-sec 以内であること
  --budget  : 環境変数 S2P_BAKE_BUDGET_SEC を小さくして変換した結果。上限を超えた分は単色になり、
              「手作業が必要なこと」に1件にまとまって出て、PMX は正常で、単色の材質はまとめられていること

判定:
  T01 report.json が ok / 読み戻し ok
  T02 独立パーサで PMX を読み、頂点・面・材質・テクスチャの数が report と一致、面の数が .blend の正解(depsgraph)と一致
  T03 元の .blend に無い余計な画像・ベイク画像の数(通常: ベイク対象数ちょうど。--budget: それ以下で、時間切れの手作業が1件)
  T04 時間(通常のみ): report の elapsed_sec が上限以内
  T05 単色に落とした材質は、パーツ×元材質ごとに 1 つ(オブジェクトごとに増えない)
"""
import argparse
import json
import os
import sys

import bpy

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_oracle as O  # noqa: E402
import s2p_testlib as T  # noqa: E402


def main():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--blend", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--grade", required=True)
    ap.add_argument("--budget", action="store_true")
    ap.add_argument("--max-sec", type=float, default=50.0)
    a = ap.parse_args(rest)

    R = T.Results("check_stress" + ("_budget" if a.budget else ""))
    rep = json.load(open(os.path.join(a.out_dir, "report.json"), encoding="utf-8"))
    man = json.load(open(a.manifest, encoding="utf-8"))
    n_bake = int(man["bake_objects"])

    R.check("T01.ok", rep.get("ok") is True, "report.ok = True", f"report.ok が True でない: {rep.get('manual')}")
    R.check("T01.readback", rep.get("readback", {}).get("ok") is True, "読み戻し検証 OK", f"読み戻し検証に問題: {rep.get('readback')}")

    pmx = (rep.get("pmx_files") or [None])[0]
    raw = None
    try:
        raw = T.parse_pmx_raw(pmx)
        R.add("T02.parse", "PASS", "独立パーサで PMX を最後まで読めた")
    except Exception as exc:  # noqa: BLE001
        R.add("T02.parse", "FAIL", f"独立パーサで PMX を読めない: {exc}")
    c = rep.get("counts", {})
    if raw is not None:
        R.check("T02.counts", raw["n_vertices"] == c.get("vertices") and raw["n_faces"] == c.get("faces")
                and len(raw["materials"]) == c.get("materials") and len(raw["textures"]) == c.get("textures"),
                "頂点・面・材質・テクスチャの数が report と一致",
                f"PMX と report の数が違う: PMX v={raw['n_vertices']} f={raw['n_faces']} m={len(raw['materials'])} t={len(raw['textures'])} / report {c}")

    bpy.ops.wm.open_mainfile(filepath=a.blend)
    exp = O.compute_expected(bpy.context)
    tris = sum(r["tris"] for r in exp["records"])
    R.check("T02.faces_vs_blend", tris == c.get("faces"), f"面の数が .blend の正解と一致({tris})", f".blend の三角形数 {tris} と PMX の面 {c.get('faces')} が違う")

    mats = rep.get("materials", [])
    baked = [m for m in mats if m.get("baked")]
    complex_flat = [m for m in mats if m.get("kind") == "COMPLEX" and not m.get("baked")]
    manual = rep.get("manual", [])
    if not a.budget:
        R.check("T03.baked_all", len(baked) == n_bake, f"ベイク対象 {n_bake} 個を全部焼いた", f"焼いた材質が {len(baked)} 個(期待 {n_bake})")
        R.check("T03.no_manual", not manual, "手作業が必要なことは無い", f"手作業が出ている: {manual[:2]}")
        R.check("T03.textures", c.get("textures") == n_bake + 1, f"テクスチャ数 = ベイク {n_bake} + 画像 1", f"テクスチャ数 {c.get('textures')}(期待 {n_bake + 1})")
        sec = float(rep.get("elapsed_sec") or 0)
        R.check("T04.time", sec <= a.max_sec, f"変換 {sec:.1f} 秒(上限 {a.max_sec:.0f} 秒)", f"変換に {sec:.1f} 秒かかった(上限 {a.max_sec:.0f} 秒)。ベイクがシーンの大きさに引きずられている可能性")
    else:
        budget_msgs = [m for m in manual if "時間の上限" in m]
        R.check("T03.manual_once", len(budget_msgs) == 1, "時間切れの手作業が 1 件にまとまっている", f"時間切れの手作業が {len(budget_msgs)} 件(1 件のはず): {manual[:3]}")
        if budget_msgs:
            R.check("T03.manual_howto", all(k in budget_msgs[0] for k in ("直し方", "--bake-size", "Alt+D")), "直し方(画像サイズ・リンク複製・画像1枚)が書かれている", "手作業の説明に直し方が足りない")
        R.check("T03.some_baked", 0 <= len(baked) < n_bake, f"上限までに {len(baked)} 個焼き、残りは単色(全部は焼いていない)", f"焼いた数 {len(baked)}(0 以上 {n_bake} 未満のはず)")
        R.check("T03.flat_no_texture", all(not m.get("texture") for m in complex_flat), "単色に落とした材質は画像を持たない", "単色に落とした材質に画像が付いている")
        R.check("T03.textures", c.get("textures") == len(baked) + 1, "テクスチャ数 = 焼いた数 + 画像 1", f"テクスチャ数 {c.get('textures')}(期待 {len(baked) + 1})")
    # 単色に落とした材質(ベイクしない・時間切れ)は、同じパーツ内の同じ元材質を 1 つにまとめる(オブジェクトごとに増やさない)
    seen, dup = {}, []
    for m in complex_flat:
        k = (m.get("part"), m.get("source_material"))
        if k in seen:
            dup.append(k)
        seen[k] = True
    R.check("T05.flat_merged", not dup, f"単色に落とした材質({len(complex_flat)}個)は、パーツ×元材質ごとに1つ",
            f"同じパーツ・同じ元材質の単色材質が重複している({len(dup)}件。例 {dup[:2]})。オブジェクトごとに材質が増えている")
    if a.budget:
        R.check("T05.has_flat", len(complex_flat) > 0, "単色に落とした材質がある(時間切れの経路を通った)", "単色に落とした材質が無い(時間切れの経路を通っていない)")

    R.save(a.grade)
    R.print_report()
    return 1 if R.summary()["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
