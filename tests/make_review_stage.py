# -*- coding: utf-8 -*-
"""
make_review_stage.py  --  レビューで見つかった「黙って壊れる」問題の回帰テスト用の、小さな .blend を何個か作る

実行:
    "/Applications/Blender.app/Contents/MacOS/Blender" -b --factory-startup -P tests/make_review_stage.py -- <出力先ディレクトリ>

出力(<出力先>/<名前>/<名前>.blend。必要な画像は同じフォルダの textures/ に置く):
    rv_multislot   複数スロットのオブジェクトにベイクが要る材質がある(スロット1以降・2つ・UV無し)。ベイク画像が真っ黒にならないか
    rv_names       材質名の重複('Wood' ×2 と 'Wood.001')・Windows の予約名の画像(aux.png ほか)・アルファ付きなのにアルファを使わない画像
    rv_glass       Glass / Refraction / ボリュームだけ / Holdout / Transparent だけ / Translucent
    rv_instances   中身が空の土台+ジオメトリノードのインスタンス / レンダー無効の仮の形を含むコレクションインスタンス / ヘアのパーティクル
    rv_lib         別の .blend からリンクしたコレクション(リンク元の .blend は、作ったあとで消す = リンク切れ)
    rv_scale       とても小さい(1e-4)が実在するオブジェクト・入れ子の小さいスケール・本当に大きさ0のオブジェクト
    rv_coords      1000 m 先にある立方体(PMX の座標が 12500 になる)
    rv_corrupt     中身が PNG ではない画像ファイル(壊れた画像)と、正しい画像
各シーンの意図は check_review_cases.py が判定する(期待値はあちらに書いてある)。
"""

import math
import os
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


def scene_dir(name):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    return d


def save(name):
    path = os.path.join(scene_dir(name), name + ".blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=path)
    for f in os.listdir(os.path.dirname(path)):
        if f.endswith(".blend1"):
            os.remove(os.path.join(os.path.dirname(path), f))
    print("[make_review_stage] saved: %s" % path)
    return path


def cube(name, size=1.0, uv=True, split=None):
    """立方体のメッシュ。split=(スロット0の面数)で、前の面をスロット0・残りをスロット1にする。"""
    bm = bmesh.new()
    if uv:
        bm.loops.layers.uv.new("UVMap")      # 先に UV 層を作っておかないと、calc_uvs=True でも UV ができない
    bmesh.ops.create_cube(bm, size=size, calc_uvs=uv)
    bm.faces.ensure_lookup_table()
    if split is not None:
        for i, f in enumerate(bm.faces):
            f.material_index = 0 if i < split else 1
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def plane(name, size=2.0):
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=size / 2.0, calc_uvs=True)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def mat_nodes(name):
    mat = bpy.data.materials.new(name)
    if hasattr(mat, "use_nodes"): mat.use_nodes = True   # 6.0 で属性ごと削除予定
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    return mat, nt, out


def mat_brick_uv(name):
    """レンガ模様(2次元の模様)。UV 座標で貼る(生成座標だと、立方体の側面で模様が1本の線につぶれて黒くなるため)"""
    mat, nt, bsdf, _ = L._mat_base(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    br = nt.nodes.new("ShaderNodeTexBrick")
    br.inputs["Color1"].default_value = (0.55, 0.18, 0.12, 1.0)
    br.inputs["Color2"].default_value = (0.40, 0.12, 0.08, 1.0)
    br.inputs["Scale"].default_value = 6.0
    nt.links.new(tc.outputs["UV"], br.inputs["Vector"])
    nt.links.new(br.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


# ---------------------------------------------------------------------------
def make_multislot():
    coll = fresh()
    red = L.mat_flat("Red", (0.9, 0.1, 0.1))
    green = L.mat_flat("Green", (0.1, 0.7, 0.2))
    brick = mat_brick_uv("BrickProc")
    noise = L.mat_procedural("NoiseProc", "noise_metal")
    checker = L.mat_node_group("CheckerGroup")
    voro = L.mat_procedural("VoronoiProc", "voronoi")
    # スロット0=単色、スロット1=ベイクが要る(以前はスロット1以降の面が全部スロット0扱いになり、真っ黒だった)
    L.add_obj("House", cube("HouseMesh", 2.0, uv=True, split=3), coll, loc=(0, 0, 1), materials=[red, brick])
    # ベイクが要る材質が2つ
    L.add_obj("TwoComplex", cube("TwoComplexMesh", 2.0, uv=True, split=3), coll, loc=(4, 0, 1), materials=[noise, checker])
    # UV が無い + 複数スロット(ベイク用の UV を自動で作る経路。作る UV が空にならないか)
    L.add_obj("NoUVMulti", cube("NoUVMesh", 2.0, uv=False, split=3), coll, loc=(8, 0, 1), materials=[green, voro])
    save("rv_multislot")


def make_names():
    coll = fresh()
    d = scene_dir("rv_names")
    td = os.path.join(d, "textures")
    # 材質名の重複: 'Wood' を2つのパーツで使い、別に自動命名の 'Wood.001' もある
    w1 = L.mat_flat("Wood", (0.6, 0.4, 0.2))
    w2 = L.mat_flat("Wood.001", (0.3, 0.2, 0.1))
    L.add_obj("WoodA", cube("WoodAMesh", 1.0), coll, loc=(0, 0, 0.5), materials=[w1])
    L.add_obj("WoodB", cube("WoodBMesh", 1.0), coll, loc=(2, 0, 0.5), materials=[w1])
    L.add_obj("WoodC", cube("WoodCMesh", 1.0), coll, loc=(4, 0, 0.5), materials=[w2])
    # Windows の予約名の画像(Mac で作った .blend で起こりうる)
    names = [("aux.png", "PNG"), ("CON.png", "PNG"), ("nul.jpg", "JPEG"), ("COM1.png", "PNG"), ("lpt3.png", "PNG")]
    for i, (fn, fmt) in enumerate(names):
        arr = L.tex_checker(64, 64, 4, (0.9, 0.9, 0.2 + 0.1 * i), (0.2, 0.3, 0.8 - 0.1 * i))
        img = L.make_image_file(os.path.splitext(fn)[0], arr, os.path.join(td, fn), fmt)
        m = L.mat_image("Img_" + os.path.splitext(fn)[0], img)
        L.add_obj("Reserved_%s" % os.path.splitext(fn)[0], plane("RsvMesh%d" % i), coll, loc=(i * 2.5, 6, 1), materials=[m])
    # アルファ付きの画像だが、材質はアルファを使っていない(PMX にはアルファを取り除いて書く)。
    # 出力先を .blend と同じフォルダにしたとき、元の画像(textures/ok_alpha_unused.png)を上書きして壊さないか
    arr = L.tex_checker(64, 64, 4, (0.9, 0.5, 0.1), (0.1, 0.5, 0.9))
    arr[..., 3] = np.linspace(0.0, 1.0, 64, dtype=np.float32)[None, :]
    img = L.make_image_file("ok_alpha_unused", arr, os.path.join(td, "ok_alpha_unused.png"), "PNG")
    m = L.mat_image("AlphaUnused", img)
    L.add_obj("AlphaUnusedPlane", plane("AlphaMesh"), coll, loc=(0, 10, 1), materials=[m])
    save("rv_names")


def make_glass():
    coll = fresh()

    def one(name, build, x):
        mat, nt, out = mat_nodes(name)
        build(nt, out)
        L.add_obj("P_" + name, plane("Mesh_" + name), coll, loc=(x, 0, 1), rot=(math.radians(90), 0, 0), materials=[mat])

    def glass(nt, out):
        g = nt.nodes.new("ShaderNodeBsdfGlass")
        g.inputs["Color"].default_value = (0.7, 0.9, 1.0, 1.0)
        nt.links.new(g.outputs[0], out.inputs["Surface"])

    def refraction(nt, out):
        g = nt.nodes.new("ShaderNodeBsdfRefraction")
        g.inputs["Color"].default_value = (0.9, 1.0, 0.8, 1.0)
        nt.links.new(g.outputs[0], out.inputs["Surface"])

    def volume(nt, out):
        v = nt.nodes.new("ShaderNodeVolumeScatter")
        nt.links.new(v.outputs[0], out.inputs["Volume"])

    def holdout(nt, out):
        h = nt.nodes.new("ShaderNodeHoldout")
        nt.links.new(h.outputs[0], out.inputs["Surface"])

    def transparent(nt, out):
        t = nt.nodes.new("ShaderNodeBsdfTransparent")
        nt.links.new(t.outputs[0], out.inputs["Surface"])

    def translucent(nt, out):
        t = nt.nodes.new("ShaderNodeBsdfTranslucent")
        t.inputs["Color"].default_value = (0.8, 0.3, 0.3, 1.0)
        nt.links.new(t.outputs[0], out.inputs["Surface"])

    for i, (nm, fn) in enumerate([("GlassBSDF", glass), ("RefractionBSDF", refraction), ("VolumeOnly", volume),
                                  ("HoldoutOnly", holdout), ("TransparentOnly", transparent), ("TranslucentBSDF", translucent)]):
        one(nm, fn, i * 2.5)
    save("rv_glass")


def make_instances():
    coll = fresh()
    flat = L.mat_flat("Flat", (0.5, 0.6, 0.7))

    # (a) 中身が空の土台 + ジオメトリノードのインスタンス(草原)。土台自体には面が無いが、インスタンスは入る
    protos = L.new_collection("Protos")
    proto = L.add_obj("GrassProto", cube("GrassProtoMesh", 0.5), protos, materials=[flat])
    base_me = bpy.data.meshes.new("GrassBaseMesh")           # 頂点も面も無い
    base = L.add_obj("GrassBase", base_me, coll, loc=(0, 0, 0))
    ng = L.build_gn_instancer("GrassGN", proto, count=5, line_offset=(1.0, 0.0, 0.0))
    L.add_gn_modifier(base, ng)

    # (b) コレクションインスタンス。元のコレクションは「ビューレイヤーから除外」。中に、レンダー無効の当たり判定用の仮の形がある
    asset = bpy.data.collections.new("Asset")
    bpy.context.scene.collection.children.link(asset)
    L.add_obj("asset_part", cube("AssetPartMesh", 1.0), asset, materials=[flat])
    proxy = L.add_obj("asset_collision_proxy", cube("AssetProxyMesh", 3.0), asset, materials=[flat])
    proxy.hide_render = True
    for i in range(2):
        e = bpy.data.objects.new("AssetInst%d" % (i + 1), None)
        e.instance_type = "COLLECTION"
        e.instance_collection = asset
        coll.objects.link(e)
        e.location = (0, 5 + 4 * i, 0)
    # 除外は最後に(オブジェクトを置いてから)
    for lc in (bpy.context.view_layer.layer_collection.children["Asset"], bpy.context.view_layer.layer_collection.children["Protos"]):
        lc.exclude = True

    # (c) ヘア(パスで描く毛)。PMX には入らないので、黙って消えず知らせる
    hb = L.add_obj("HairBase", plane("HairBaseMesh", 3.0), coll, loc=(10, 0, 0), materials=[flat])
    mod = hb.modifiers.new("hair", "PARTICLE_SYSTEM")
    st = mod.particle_system.settings
    st.type = "HAIR"
    st.count = 20
    st.hair_length = 0.4
    st.render_type = "PATH"
    save("rv_instances")


def make_lib():
    d = scene_dir("rv_lib")
    lib_path = os.path.join(d, "lib.blend")
    coll = fresh()
    chair = bpy.data.collections.new("Chair")
    bpy.context.scene.collection.children.link(chair)
    L.add_obj("ChairSeat", cube("ChairSeatMesh", 1.0), chair, materials=[L.mat_procedural("ChairWood", "brushed")])
    bpy.ops.wm.save_as_mainfile(filepath=lib_path)

    coll = fresh()
    L.add_obj("LocalCube", cube("LocalCubeMesh", 1.0), coll, loc=(0, 0, 0.5), materials=[L.mat_flat("LocalMat", (0.2, 0.6, 0.9))])
    main_path = os.path.join(d, "rv_lib.blend")
    bpy.ops.wm.save_as_mainfile(filepath=main_path)
    with bpy.data.libraries.load(lib_path, link=True, relative=True) as (src, dst):
        dst.collections = ["Chair"]
    for i in range(2):
        e = bpy.data.objects.new("ChairInst%d" % (i + 1), None)
        e.instance_type = "COLLECTION"
        e.instance_collection = bpy.data.collections["Chair"]
        coll.objects.link(e)
        e.location = (3 + 3 * i, 0, 0)
    bpy.ops.wm.save_as_mainfile(filepath=main_path)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=main_path)
    os.remove(lib_path)         # リンク元を消す(リンク切れにする)
    for f in os.listdir(d):
        if f.endswith(".blend1"):
            os.remove(os.path.join(d, f))
    print("[make_review_stage] saved: %s (lib.blend は消した)" % main_path)


def make_scale():
    coll = fresh()
    m = L.mat_flat("S", (0.7, 0.5, 0.3))
    # とても小さいが実在する(0.0001 倍)。「大きさ0」として落とされてはいけない
    L.add_obj("Tiny", cube("TinyMesh", 2.0), coll, loc=(0, 0, 0), scale=(1e-4, 1e-4, 1e-4), materials=[m])
    # 親 0.01 × 子 0.01(ワールドでは 0.0001)
    pe = L.add_empty("ParentSmall", coll, loc=(3, 0, 0), scale=(0.01, 0.01, 0.01))
    L.add_obj("ChildSmall", cube("ChildSmallMesh", 2.0), coll, parent=pe, scale=(0.01, 0.01, 0.01), materials=[m])
    # 本当に大きさ0(つぶれている)。落とされて警告が出るのが正しい
    L.add_obj("FlatZero", cube("FlatZeroMesh", 2.0), coll, loc=(6, 0, 0), scale=(0.0, 1.0, 1.0), materials=[m])
    # 普通の大きさ(これは当然入る)
    L.add_obj("Normal", cube("NormalMesh", 2.0), coll, loc=(9, 0, 1), materials=[m])
    save("rv_scale")


def make_coords():
    coll = fresh()
    m = L.mat_flat("Far", (0.4, 0.8, 0.4))
    L.add_obj("FarCube", cube("FarMesh", 2.0), coll, loc=(1000, 0, 1), materials=[m])
    L.add_obj("NearCube", cube("NearMesh", 2.0), coll, loc=(0, 0, 1), materials=[m])
    save("rv_coords")


def make_corrupt():
    coll = fresh()
    d = scene_dir("rv_corrupt")
    td = os.path.join(d, "textures")
    os.makedirs(td, exist_ok=True)
    with open(os.path.join(td, "corrupt.png"), "wb") as f:
        f.write(b"this is not a png at all")
    bad = bpy.data.images.load(os.path.join(td, "corrupt.png"))
    L.add_obj("BadPlane", plane("BadMesh"), coll, loc=(0, 0, 1), materials=[L.mat_image("BadImage", bad)])
    arr = L.tex_checker(32, 32, 4, (0.9, 0.9, 0.2), (0.2, 0.3, 0.8))
    good = L.make_image_file("good", arr, os.path.join(td, "good.png"), "PNG")
    L.add_obj("GoodPlane", plane("GoodMesh"), coll, loc=(3, 0, 1), materials=[L.mat_image("GoodImage", good)])
    save("rv_corrupt")


if __name__ == "__main__":
    make_multislot()
    make_names()
    make_glass()
    make_instances()
    make_lib()
    make_scale()
    make_coords()
    make_corrupt()
