# -*- coding: utf-8 -*-
"""
make_edge_stage.py  --  「変なもの」を入れたときに落ちない・黙って壊れない、を確かめるための小さな .blend を何個か作る

実行:
    "/Applications/Blender.app/Contents/MacOS/Blender" -b --factory-startup -P tests/make_edge_stage.py -- <出力先ディレクトリ>

出力(<出力先>/ の下):
    edge_empty.blend          何も無いシーン(ライトもカメラも無い)
    edge_lights_only.blend    ライトとカメラだけ
    edge_hidden_only.blend    全部隠してあるメッシュだけ
    edge_wire_only.blend      面を持たないメッシュ(点と辺だけ)+ ごく小さい普通のメッシュ1個
    edge_names.blend          + edge_names.manifest.json
        同じファイル名の別の画像(textures/a/wood.png と textures/b/wood.png)、PMX に書けない名前・長い名前・
        '全ての親' という名前のオブジェクト、ファイル名に使えない文字を含む材質名(ベイクの画像ファイル名に影響)、
        大文字拡張子(.JPG/.PNG)、TGA/BMP、日本語のフォルダ名の中の画像
期待(check_edge_cases.py / check_pmx_v2.py が判定):
    - 変換が Python の例外(Traceback)で落ちない。結果が失敗(ok=false)でも、日本語の説明が report に入る
    - edge_names は通常のステージと同じく、全部のオブジェクトが PMX に入り、画像が別々に出力され、名前が cp932 15 バイト以内で重複しない
"""

import json
import math
import os
import shutil
import sys

import bmesh
import bpy
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_scenelib as L  # noqa: E402


def _out():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    if not rest:
        raise SystemExit("出力先ディレクトリを指定してください: -- <出力先ディレクトリ>")
    return os.path.abspath(rest[0])


OUT = _out()
os.makedirs(OUT, exist_ok=True)


def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene.collection


def save(name):
    path = os.path.join(OUT, name)
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=path)
    for f in os.listdir(OUT):
        if f.endswith(".blend1"):
            os.remove(os.path.join(OUT, f))
    print(f"[make_edge_stage] saved: {path}")


def make_empty():
    fresh()
    save("edge_empty.blend")


def make_lights_only():
    coll = fresh()
    L.add_camera_and_sun(coll)
    sd = bpy.data.lights.new("Pt", "POINT")
    po = bpy.data.objects.new("Pt", sd)
    coll.objects.link(po)
    save("edge_lights_only.blend")


def make_hidden_only():
    coll = fresh()
    m = L.mat_flat("HiddenMat", (1, 0, 0))
    for i in range(3):
        o = L.add_obj(f"Hidden_{i}", L.mesh_from_bm(f"H{i}", L.bm_cube((1, 1, 1))), coll, loc=(i * 2, 0, 0), materials=[m])
        if i == 0:
            o.hide_set(True)
        elif i == 1:
            o.hide_viewport = True
        else:
            o.hide_render = True
    save("edge_hidden_only.blend")


def make_wire_only():
    coll = fresh()
    me = bpy.data.meshes.new("WireMesh")
    me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (5, 5, 5)], [(0, 1), (1, 2), (2, 3)], [])
    me.update()
    L.add_obj("Wire_Only", me, coll)
    pts = bpy.data.meshes.new("PointsOnly")
    pts.from_pydata([(0, 0, 0), (2, 0, 0), (0, 2, 0)], [], [])
    L.add_obj("Points_Only", pts, coll, loc=(3, 3, 0))
    m = L.mat_flat("TinyMat", (0.2, 0.8, 0.3))
    L.add_obj("Tiny_Quad", L.mesh_grid("TinyQuad", 0.5, 0.5, 1, 1), coll, loc=(-2, 0, 0), materials=[m])
    save("edge_wire_only.blend")


def make_names():
    coll = fresh()
    tex = os.path.join(OUT, "textures")
    if os.path.isdir(tex):
        shutil.rmtree(tex)
    M = {"scene": "realistic", "materials": {}, "hidden": {}, "not_geometry": [], "must_not_materials": [], "expect_manual": [], "names": {}, "notes": []}
    mats = {}

    def stat(arr):
        rgb = arr[..., :3].reshape(-1, 3)
        return {"image_size": [int(arr.shape[1]), int(arr.shape[0])], "image_mean": [float(x) for x in rgb.mean(axis=0)], "image_mean_tol": 0.03}

    def add_img_obj(obj_name, mat_name, arr, rel_path, fmt="PNG", x=0.0, extra=None, **intent):
        img = L.make_image_file(os.path.basename(rel_path), arr, os.path.join(OUT, rel_path), fmt)
        mat = L.mat_image(mat_name, img)
        mats[mat_name] = mat
        d = dict(kind="SIMPLE_IMAGE", baked=False, alpha_mode="OPAQUE", must_texture=True, double_sided=True)
        d.update(stat(arr))
        d.update(intent)
        M["materials"][mat_name] = d
        L.add_obj(obj_name, L.mesh_grid(obj_name, 1.0, 1.0, 1, 1), coll, loc=(x, 0, 0.5), rot=(math.radians(90), 0, 0), materials=[mat])
        return mat

    # 1. 同じファイル名の別の画像(出力で上書きし合ってはいけない)
    a = L.tex_gradient(64, 64, (0.9, 0.2, 0.1), (0.5, 0.1, 0.05), stripes=4)
    b = L.tex_gradient(64, 64, (0.1, 0.2, 0.9), (0.05, 0.1, 0.5), stripes=4)
    add_img_obj("Edge_Wood_A", "Wood_A", a, "textures/a/wood.png", x=0.0, distinct_from="Wood_B")
    add_img_obj("Edge_Wood_B", "Wood_B", b, "textures/b/wood.png", x=1.5, distinct_from="Wood_A")
    # 2. 大文字の拡張子 / TGA / BMP / 日本語フォルダの中の画像
    add_img_obj("Edge_Upper_JPG", "Upper_JPG", L.tex_gradient(48, 32, (0.2, 0.9, 0.3), (0.1, 0.4, 0.1)), "textures/UPPER.JPG", "JPEG", x=3.0, image_mean_tol=0.07)
    add_img_obj("Edge_Upper_PNG", "Upper_PNG", L.tex_checker(32, 32, 4, (0.9, 0.9, 0.1), (0.3, 0.3, 0.05)), "textures/UPPER2.PNG", x=4.5)
    add_img_obj("Edge_TGA", "Tex_TGA", L.tex_gradient(40, 40, (0.9, 0.5, 0.9), (0.3, 0.1, 0.3)), "textures/tex_tga.tga", "TARGA", x=6.0)
    add_img_obj("Edge_BMP", "Tex_BMP", L.tex_gradient(40, 40, (0.5, 0.9, 0.9), (0.1, 0.3, 0.3)), "textures/tex_bmp.bmp", "BMP", x=7.5)
    add_img_obj("Edge_JP_Folder", "JP_Folder_Tex", L.tex_checker(32, 32, 2, (0.95, 0.5, 0.2), (0.2, 0.2, 0.8)), "textures/日本語フォルダ/ロゴ画像.png", x=9.0)
    # 3. ファイル名に使えない文字を含む材質名(ベイクの画像ファイル名に影響する)
    weird = ["Mat/Slash\\\\Back", "Mat:Colon*Q?<>|", " lead space", "trail space ", "A" * 60, "素材_全角①②③", "CON", "wood"]
    for i, nm in enumerate(weird):
        m = L.mat_procedural(nm, "voronoi")
        mats[nm] = m
        M["materials"][m.name] = dict(kind="COMPLEX", baked=True, must_texture=True, alpha_mode="OPAQUE", image_nonflat=True)
        L.add_obj(f"Weird_Mat_{i}", L.mesh_grid(f"Weird{i}", 1.0, 1.0, 1, 1), coll, loc=(i * 1.5, 3.0, 0.5), rot=(math.radians(90), 0, 0), materials=[m])
    # 4. 名前: 長い・同じ書き出し・'全ての親'・バックスラッシュ・スラッシュ・先頭が空白・絵文字
    flat = L.mat_flat("NameTest_Flat", (0.3, 0.6, 0.9))
    M["materials"]["NameTest_Flat"] = dict(kind="FLAT", baked=False, flat_color=[0.3, 0.6, 0.9], alpha_mode="OPAQUE", double_sided=True)
    names = ["全ての親", "Root", "センター", "Obj/With/Slash", "Obj\\\\BackSlash", " Lead", "Trail ", "😀😀😀😀😀", "A" * 60, "ある日突然ステージが出来上がるのでありました"[:20],
             "Same_Prefix_That_Is_Long_1", "Same_Prefix_That_Is_Long_2", "Same_Prefix_That_Is_Long_3", "①②③④⑤⑥⑦⑧", "ｱｲｳｴｵｶｷｸｹｺ半角カナ"]
    for i, nm in enumerate(names):
        L.add_obj(nm, L.mesh_from_bm(f"N{i}", L.bm_cube((0.5, 0.5, 0.5), (0, 0, 0.25))), coll, loc=(i * 1.2, 6.0, 0.0), materials=[flat])
    M["names"] = {"all_special_names": names}
    # 5. 同名の画像を使う材質が2つ(1つの画像を共有)
    shared_arr = L.tex_checker(16, 16, 2, (0.5, 0.5, 0.9), (0.9, 0.9, 0.5))
    simg = L.make_image_file("shared.png", shared_arr, os.path.join(OUT, "textures", "shared.png"))
    for k in (1, 2):
        mm = L.mat_image(f"Shared_Img_{k}", simg)
        M["materials"][mm.name] = dict(kind="SIMPLE_IMAGE", baked=False, alpha_mode="OPAQUE", must_texture=True, double_sided=True, **stat(shared_arr))
        L.add_obj(f"Shared_{k}", L.mesh_grid(f"Shared{k}", 1.0, 1.0, 1, 1), coll, loc=(k * 1.5, -3.0, 0.5), rot=(math.radians(90), 0, 0), materials=[mm])
    L.add_camera_and_sun(coll)
    M["not_geometry"] = ["TestCam", "TestSun"]
    save("edge_names.blend")
    with open(os.path.join(OUT, "edge_names.manifest.json"), "w", encoding="utf-8") as f:
        json.dump(M, f, ensure_ascii=False, indent=2)


make_empty()
make_lights_only()
make_hidden_only()
make_wire_only()
make_names()
