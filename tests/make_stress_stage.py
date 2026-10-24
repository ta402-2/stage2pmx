# -*- coding: utf-8 -*-
"""
make_stress_stage.py  --  「オブジェクトが多く、しかもベイク(計算模様を画像にする作業)が必要な材質が多い」ステージ

ベイクは Cycles を 1 回ごとに起動する。シーン全体を毎回読み込むと、オブジェクトが数千あるだけで 1 回が何倍も遅くなり、
ベイク対象が数千になると何時間も掛かる、という弱点を見つけたので、その退行を防ぐためのシーン。

実行:
    "/Applications/Blender.app/Contents/MacOS/Blender" -b --factory-startup \
        -P tests/make_stress_stage.py -- <出力先ディレクトリ> [--objects 2000] [--bake 200]

出力:
    <出力先>/stress_bake.blend
    <出力先>/stress_bake.manifest.json   (オブジェクト数・ベイク対象数・材質)

構成:
    - 第1階層コレクション 20 個に、別々のメッシュを持つ立方体を --objects 個(既定 2000)。
    - 先頭の --bake 個(既定 200)は、計算模様の材質(10 種を使い回し)。残りは単色 5 種。
      → ベイクが必要な (オブジェクト × 材質) がちょうど --bake 個。形が別々なので 1 個ずつ焼く必要がある。
    - 画像1枚の材質のオブジェクトも 1 個入れて、ベイク以外の経路も通す。
"""

import json
import math
import os
import sys

import bpy

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_scenelib as L  # noqa: E402


def _args():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    if not rest:
        raise SystemExit("出力先ディレクトリを指定してください: -- <出力先ディレクトリ> [--objects N] [--bake M]")
    out = os.path.abspath(rest[0])
    n_obj, n_bake = 2000, 200
    for i, a in enumerate(rest):
        if a == "--objects":
            n_obj = int(rest[i + 1])
        if a == "--bake":
            n_bake = int(rest[i + 1])
    return out, n_obj, min(n_bake, n_obj)


OUT, N_OBJ, N_BAKE = _args()
TEX = os.path.join(OUT, "textures")
BLEND = os.path.join(OUT, "stress_bake.blend")
os.makedirs(TEX, exist_ok=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    tile = L.make_image_file("stress_tile", L.tex_checker(64, 64, 8, (0.2, 0.3, 0.6), (0.7, 0.8, 0.9), line=(0.1, 0.1, 0.1)), os.path.join(TEX, "stress_tile.png"))
    flats = [L.mat_flat(f"Stress_Flat_{i}", c) for i, c in enumerate([(0.8, 0.2, 0.2), (0.2, 0.8, 0.2), (0.2, 0.2, 0.8), (0.8, 0.8, 0.2), (0.5, 0.5, 0.5)])]
    kinds = ["noise_metal", "brushed", "voronoi", "brick"]
    procs = [L.mat_procedural(f"Stress_Proc_{i:02d}", kind=kinds[i % len(kinds)]) for i in range(10)]
    img_mat = L.mat_image("Stress_Image", tile)
    colls = [L.new_collection(f"Zone_{i:02d}") for i in range(20)]
    cols = int(math.ceil(math.sqrt(N_OBJ)))
    for i in range(N_OBJ):
        me = L.mesh_from_bm(f"Stress_Mesh_{i:05d}", L.bm_cube(size=(0.8, 0.8, 0.8)))
        if i < N_BAKE:
            mat = procs[i % len(procs)]
        elif i == N_BAKE:
            mat = img_mat
        else:
            mat = flats[i % len(flats)]
        me.materials.append(mat)
        L.add_obj(f"Stress_{i:05d}", me, colls[i % len(colls)], loc=((i % cols) * 1.2, (i // cols) * 1.2, 0.0))
    L.add_camera_and_sun(colls[0], cam_loc=(cols * 0.6, -cols * 1.2, cols * 0.8), look_at=(cols * 0.6, cols * 0.6, 0))
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=BLEND)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=BLEND)
    man = {"scene": "stress_bake", "objects": N_OBJ, "bake_objects": N_BAKE, "procedural_materials": [m.name for m in procs],
           "note": "別々のメッシュのオブジェクトが N_BAKE 個、計算模様の材質 → ベイクが N_BAKE 回必要。シーンの大きさに依らず1回あたり一定の時間で焼けるはず"}
    with open(os.path.join(OUT, "stress_bake.manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    print(f"[make_stress_stage] saved: {BLEND}  objects={N_OBJ} bake_objects={N_BAKE}")


main()
