# -*- coding: utf-8 -*-
"""
make_big_stage.py  --  100万頂点以上の「重いステージ」(単純な材質)。速度・分割・警告・パーツのまとめ方のテスト用

実行:
    "/Applications/Blender.app/Contents/MacOS/Blender" -b --factory-startup \
        -P tests/make_big_stage.py -- <出力先ディレクトリ> [--objects 320] [--grid 60]

出力:
    <出力先>/big_stage.blend
    <出力先>/big_stage.manifest.json   (頂点数・パーツの数・コレクションの数)
    <出力先>/textures/big_tile.png

構成(既定):
    - 8個の第1階層コレクション(Zone_A〜Zone_H)に、トップレベルのオブジェクトを 40 個ずつ = 320 個
      → 既定の「パーツ = 一番上の親」だと 100 を超えるので、第1階層のコレクション単位にまとめられるはず
    - 各オブジェクトは 60x60 マスの高密度グリッド(約 3,700 頂点)に少し凸凹を付けたもの → 合計 約 119 万頂点
    - 材質は単純なもの 12 種(単色10 + 半透明2)と、画像1枚の材質2種(ベイク不要)。重くなるのは頂点数だけ
"""

import json
import math
import os
import sys

import bpy
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_scenelib as L  # noqa: E402


def _args():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    if not rest:
        raise SystemExit("出力先ディレクトリを指定してください: -- <出力先ディレクトリ> [--objects N] [--grid M]")
    out = os.path.abspath(rest[0])
    n_obj, grid = 320, 60
    for i, a in enumerate(rest):
        if a == "--objects":
            n_obj = int(rest[i + 1])
        if a == "--grid":
            grid = int(rest[i + 1])
    return out, n_obj, grid


OUT, N_OBJ, GRID = _args()
TEX = os.path.join(OUT, "textures")
BLEND = os.path.join(OUT, "big_stage.blend")
os.makedirs(TEX, exist_ok=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    tile = L.make_image_file("big_tile", L.tex_checker(128, 128, 8, (0.2, 0.3, 0.6), (0.7, 0.8, 0.9), line=(0.1, 0.1, 0.1)), os.path.join(TEX, "big_tile.png"))
    tile2 = L.make_image_file("big_tile2", L.tex_gradient(128, 128, (0.9, 0.6, 0.2), (0.3, 0.1, 0.05), stripes=8), os.path.join(TEX, "big_tile2.png"))
    mats = []
    colors = [(0.8, 0.2, 0.2), (0.2, 0.8, 0.2), (0.2, 0.2, 0.8), (0.8, 0.8, 0.2), (0.2, 0.8, 0.8), (0.8, 0.2, 0.8), (0.5, 0.5, 0.5), (0.9, 0.5, 0.1), (0.1, 0.5, 0.9), (0.4, 0.9, 0.4)]
    for i, c in enumerate(colors):
        mats.append(L.mat_flat(f"Big_Flat_{i:02d}", c, roughness=0.5))
    mats.append(L.mat_flat("Big_Glass_A", (0.7, 0.9, 1.0), roughness=0.05, alpha=0.3))
    mats.append(L.mat_flat("Big_Glass_B", (1.0, 0.8, 0.8), roughness=0.05, alpha=0.6))
    mats.append(L.mat_image("Big_Image_A", tile, roughness=0.6))
    mats.append(L.mat_image("Big_Image_B", tile2, roughness=0.6))

    zones = "ABCDEFGH"
    colls = [L.new_collection(f"Zone_{z}") for z in zones]
    per = max(1, N_OBJ // len(zones))
    total_v = 0
    idx = 0
    cols = int(math.ceil(math.sqrt(per)))
    for zi, coll in enumerate(colls):
        for k in range(per):
            gx, gy = k % cols, k // cols
            phase = (zi * 7 + k) * 0.37
            me = L.mesh_grid(f"Big_{zones[zi]}_{k:03d}", 1.8, 1.8, GRID, GRID, z_fn=lambda x, y, p=phase: 0.08 * np.sin(x * 5 + p) * np.cos(y * 4 - p))
            L.shade_smooth(me)
            me.materials.append(mats[idx % len(mats)])
            L.add_obj(f"Big_{zones[zi]}_{k:03d}", me, coll, loc=(zi * (cols * 2.0 + 1.0) + gx * 2.0, gy * 2.0, 0.0))
            total_v += len(me.vertices)
            idx += 1
    L.add_camera_and_sun(colls[0], cam_loc=(40, -40, 30), look_at=(20, 10, 0))
    bpy.context.view_layer.update()
    bpy.ops.wm.save_as_mainfile(filepath=BLEND)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=BLEND)
    man = {"scene": "big", "objects": idx, "top_level_roots": idx, "collections": len(zones), "blender_vertices": total_v,
           "triangles": idx * GRID * GRID * 2, "grid": GRID, "materials": [m.name for m in mats],
           "note": "トップレベルが 100 を超えるので、パーツは第1階層コレクション単位(8個)にまとめられるはず。頂点が 50万 超なので警告が出るはず"}
    with open(os.path.join(OUT, "big_stage.manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2)
    print(f"[make_big_stage] saved: {BLEND}  objects={idx} vertices={total_v} triangles={man['triangles']}")


main()
