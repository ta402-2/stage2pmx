"""
stage2pmx テスト用ステージ生成スクリプト

目的:
    MMD Tools (v4.5.14) でPMXに変換したときに「問題が起きる」ことが分かっている
    状況を、1つの .blend の中にケースごとに再現する。各ケースは専用の一意な
    オブジェクト名・材質名を持つ（PMXでは同じ材質が統合されるため、材質名で
    パーツを識別する）。

実行方法 (Blenderの設定を汚さないので必ず --factory-startup を付ける):
    "/Applications/Blender.app/Contents/MacOS/Blender" -b --factory-startup \
        -P "<このファイル>" -- "<出力先ディレクトリ>"

    出力先ディレクトリの下に以下を作る:
        <出力先>/test_stage.blend
        <出力先>/textures/*.png

対象: Blender 4.2 LTS 〜 5.2。コードは Python 3.11 構文のみを使う。
"""

import math
import os
import sys

import bpy
import mathutils

# ---------------------------------------------------------------------------
# 引数処理
# ---------------------------------------------------------------------------

def _get_output_dir() -> str:
    argv = sys.argv
    if "--" in argv:
        idx = argv.index("--")
        rest = argv[idx + 1 :]
    else:
        rest = []
    if not rest:
        raise SystemExit(
            "出力先ディレクトリを指定してください: -- <出力先ディレクトリ>"
        )
    return os.path.abspath(rest[0])


OUTPUT_DIR = _get_output_dir()
TEXTURES_DIR = os.path.join(OUTPUT_DIR, "textures")
BLEND_PATH = os.path.join(OUTPUT_DIR, "test_stage.blend")

os.makedirs(TEXTURES_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 共通ヘルパー
# ---------------------------------------------------------------------------

def reset_scene() -> None:
    """空シーンにする（factory-startup のデフォルトCube等を消す）"""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def link(obj: bpy.types.Object, collection: bpy.types.Collection | None = None) -> bpy.types.Object:
    coll = collection or bpy.context.scene.collection
    coll.objects.link(obj)
    return obj


def new_mesh_object(name: str, mesh: bpy.types.Mesh) -> bpy.types.Object:
    mesh.name = name
    obj = bpy.data.objects.new(name, mesh)
    return link(obj)


def set_active(obj: bpy.types.Object) -> None:
    bpy.context.view_layer.objects.active = obj
    for o in bpy.context.selected_objects:
        o.select_set(False)
    obj.select_set(True)


def save_png(name: str, w: int, h: int, pixel_fn) -> str:
    """pixel_fn(x, y, w, h) -> (r, g, b, a) の 0..1 float を返す関数から
    PNG を作って textures_dir に保存し、絶対パスを返す。"""
    img = bpy.data.images.new(name, w, h, alpha=True)
    pixels = [0.0] * (w * h * 4)
    for y in range(h):
        for x in range(w):
            r, g, b, a = pixel_fn(x, y, w, h)
            i = (y * w + x) * 4
            pixels[i + 0] = r
            pixels[i + 1] = g
            pixels[i + 2] = b
            pixels[i + 3] = a
    img.pixels[:] = pixels
    abspath = os.path.join(TEXTURES_DIR, f"{name}.png")
    img.filepath_raw = abspath
    img.file_format = "PNG"
    img.save()
    # いったん破棄してファイルから読み直す -> 確実に source='FILE' の
    # 画像データブロックにする（Generated のままだと後工程で扱いにくい）
    bpy.data.images.remove(img)
    img2 = bpy.data.images.load(abspath, check_existing=True)
    return img2


def make_missing_image(name: str, rel_path: str) -> bpy.types.Image:
    """存在しないファイルを参照する画像データブロックを作る（T18用）"""
    img = bpy.data.images.new(name, 4, 4, alpha=True)
    # Generated のままだと「存在しない参照」にならないので、ファイル参照に切替える
    img.source = "FILE"
    img.filepath = rel_path  # //textures/....png 形式。実ファイルは作らない
    return img


# --- ピクセルパターン ---

def checker_brown(x, y, w, h):
    cell = max(1, w // 8)
    on = ((x // cell) + (y // cell)) % 2 == 0
    if on:
        return (0.45, 0.28, 0.12, 1.0)
    return (0.22, 0.13, 0.06, 1.0)


def checker_tile_marker(x, y, w, h):
    # T12用: 2x2の荒いチェッカー。Mappingでスケール4倍したときに
    # タイルが繰り返されたかどうかを目視でも分かるようにする
    cell = max(1, w // 2)
    on = ((x // cell) + (y // cell)) % 2 == 0
    if on:
        return (0.9, 0.85, 0.2, 1.0)
    return (0.1, 0.1, 0.5, 1.0)


def solid(r, g, b, a=1.0):
    def _fn(x, y, w, h):
        return (r, g, b, a)
    return _fn


NORMAL_FLAT = solid(128 / 255, 128 / 255, 1.0, 1.0)  # (128,128,255) 平らな法線マップ色
ROUGH_GRAY = solid(0.5, 0.5, 0.5, 1.0)


def pbr_basecolor(x, y, w, h):
    # 赤レンガ風のだんだら模様（プロシージャルではなく「正しい画像」側として使う）
    cell_h = max(1, h // 4)
    row = y // cell_h
    offset = (w // 8) if row % 2 == 0 else 0
    cell_w = max(1, w // 6)
    on = (((x + offset) // cell_w) % 2) == 0
    if on:
        return (0.55, 0.12, 0.08, 1.0)
    return (0.35, 0.08, 0.05, 1.0)


def leaf_rgba(x, y, w, h):
    cx, cy = w / 2, h / 2
    dx, dy = (x + 0.5 - cx) / (w / 2), (y + 0.5 - cy) / (h / 2)
    inside = (dx * dx + dy * dy) <= 1.0
    if inside:
        return (0.10, 0.55, 0.12, 1.0)
    return (0.10, 0.55, 0.12, 0.0)


def uv2_marker(x, y, w, h):
    # 左半分=赤 右半分=青。2本目のUVがこの画像のどちらを向いているか判別用
    if x < w / 2:
        return (0.9, 0.05, 0.05, 1.0)
    return (0.05, 0.05, 0.9, 1.0)


# --- マテリアル ---

def new_material(name: str):
    mat = bpy.data.materials.new(name)
    if hasattr(mat, "use_nodes"): mat.use_nodes = True   # 6.0 で属性ごと削除予定
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def add_image_node(nt, image, location=(-400, 0), non_color=False):
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = image
    node.location = location
    if non_color and hasattr(image, "colorspace_settings"):
        try:
            image.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
    return node


def set_alpha_blend(mat, mode="BLEND"):
    """4.2(EEVEE legacy)と5.x(EEVEE Next)の両方のブレンド設定を触る"""
    if hasattr(mat, "blend_method"):
        try:
            mat.blend_method = mode
        except Exception:
            pass
    if hasattr(mat, "surface_render_method"):
        try:
            mat.surface_render_method = "BLENDED" if mode != "OPAQUE" else "DITHERED"
        except Exception:
            pass
    if hasattr(mat, "show_transparent_back"):
        mat.show_transparent_back = False


def apply_simple_uv(obj: bpy.types.Object) -> None:
    """既定のUV(アクティブUVマップ)を 0..1 で単純平面展開する"""
    set_active(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project()
    bpy.ops.object.mode_set(mode="OBJECT")


def point_at(obj: bpy.types.Object, target: tuple[float, float, float]) -> None:
    direction = mathutils.Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


# ---------------------------------------------------------------------------
# ステージ共通: ワールド・カメラ・ライト
# ---------------------------------------------------------------------------

def build_environment():
    world = bpy.data.worlds.new("TestWorld")
    bpy.context.scene.world = world
    if hasattr(world, "use_nodes"): world.use_nodes = True   # 6.0 で属性ごと削除予定
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.55, 0.70, 0.85, 1.0)
        bg.inputs[1].default_value = 1.0
    if hasattr(world, "color"):
        world.color = (0.55, 0.70, 0.85)

    cam_data = bpy.data.cameras.new("TestCam")
    cam_obj = bpy.data.objects.new("TestCam", cam_data)
    link(cam_obj)
    cam_obj.location = (16.0, -16.0, 13.0)
    point_at(cam_obj, (0.0, 0.0, 1.0))
    bpy.context.scene.camera = cam_obj

    sun_data = bpy.data.lights.new("TestSun", type="SUN")
    sun_data.energy = 3.0
    sun_obj = bpy.data.objects.new("TestSun", sun_data)
    link(sun_obj)
    sun_obj.location = (0.0, 0.0, 10.0)
    sun_obj.rotation_euler = (math.radians(55), 0.0, math.radians(35))

    return cam_obj, sun_obj


# ---------------------------------------------------------------------------
# 各テストケース
# ---------------------------------------------------------------------------

def make_T01_floor():
    """床。画像をBase Colorに直結（正常系）"""
    bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0, 0, 0))
    obj = bpy.context.active_object
    obj.name = "T01_floor"

    img = save_png("T01_floor_basecolor", 64, 64, checker_brown)
    mat, nt, bsdf, out = new_material("T01_floor")
    tex = add_image_node(nt, img)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.append(mat)
    return obj


def make_T02_pbr_wall():
    """Base Color画像＋法線マップ画像＋粗さ画像（PBR構成）"""
    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(-9, -9, 1.5))
    obj = bpy.context.active_object
    obj.name = "T02_pbr_wall"
    obj.rotation_euler = (math.radians(90), 0, 0)

    img_base = save_png("T02_pbr_wall_basecolor", 64, 64, pbr_basecolor)
    img_nrm = save_png("T02_pbr_wall_normal", 32, 32, NORMAL_FLAT)
    img_rgh = save_png("T02_pbr_wall_roughness", 32, 32, ROUGH_GRAY)

    mat, nt, bsdf, out = new_material("T02_pbr_wall")
    tex_base = add_image_node(nt, img_base, location=(-600, 200))
    nt.links.new(tex_base.outputs["Color"], bsdf.inputs["Base Color"])

    tex_rgh = add_image_node(nt, img_rgh, location=(-600, -50), non_color=True)
    nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    tex_nrm = add_image_node(nt, img_nrm, location=(-600, -300), non_color=True)
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (-300, -300)
    nt.links.new(tex_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.append(mat)
    return obj


def make_T02b_trap():
    """Base Colorはプロシージャル(Noise)、法線マップ画像だけがある
    (MMD Toolsは出力ノードから最初に見つかった画像を拾うため、
     法線マップ画像を色として誤って拾う罠)"""
    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(-9, -4, 1.5))
    obj = bpy.context.active_object
    obj.name = "T02b_trap"
    obj.rotation_euler = (math.radians(90), 0, 0)

    img_nrm = save_png("T02b_trap_normal", 32, 32, NORMAL_FLAT)

    mat, nt, bsdf, out = new_material("T02b_trap")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.location = (-600, 200)
    noise.inputs["Scale"].default_value = 8.0
    nt.links.new(noise.outputs["Color"], bsdf.inputs["Base Color"])

    tex_nrm = add_image_node(nt, img_nrm, location=(-600, -300), non_color=True)
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (-300, -300)
    nt.links.new(tex_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    obj.data.materials.append(mat)
    return obj


def make_T03_procedural():
    """Brick や Noise などのプロシージャルをBase Colorに"""
    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(-9, 1, 1.5))
    obj = bpy.context.active_object
    obj.name = "T03_procedural"
    obj.rotation_euler = (math.radians(90), 0, 0)

    mat, nt, bsdf, out = new_material("T03_procedural")
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.location = (-600, 0)
    brick.inputs["Color1"].default_value = (0.6, 0.55, 0.5, 1.0)
    brick.inputs["Color2"].default_value = (0.4, 0.35, 0.3, 1.0)
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])

    obj.data.materials.append(mat)
    return obj


def make_T04_glass():
    """Principled の Alpha 0.3（4.2以降のブレンド設定も適切に）"""
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(-9, 6, 1.0))
    obj = bpy.context.active_object
    obj.name = "T04_glass"
    obj.rotation_euler = (math.radians(90), 0, 0)

    mat, nt, bsdf, out = new_material("T04_glass")
    bsdf.inputs["Base Color"].default_value = (0.75, 0.85, 0.9, 1.0)
    bsdf.inputs["Alpha"].default_value = 0.3
    bsdf.inputs["Roughness"].default_value = 0.05
    set_alpha_blend(mat, "BLEND")

    obj.data.materials.append(mat)
    return obj


def make_T05_leaf():
    """アルファ付きPNGのAlphaをPrincipledのAlphaに接続"""
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(-9, 9, 0.5))
    obj = bpy.context.active_object
    obj.name = "T05_leaf"
    obj.rotation_euler = (math.radians(90), 0, 0)

    img = save_png("T05_leaf", 32, 32, leaf_rgba)

    mat, nt, bsdf, out = new_material("T05_leaf")
    tex = add_image_node(nt, img)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    set_alpha_blend(mat, "CLIP")

    obj.data.materials.append(mat)
    return obj


def make_T06_curve_rail():
    """ベベル付きカーブの手すり"""
    curve_data = bpy.data.curves.new("T06_curve_rail", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.04
    curve_data.bevel_resolution = 4
    curve_data.fill_mode = "FULL"

    spline = curve_data.splines.new("BEZIER")
    spline.bezier_points.add(3)
    pts = [(-4, -2, 1.0), (-1, -2, 1.0), (1, -2, 1.0), (4, -2, 1.0)]
    for bp, (x, y, z) in zip(spline.bezier_points, pts):
        bp.co = (x, y, z)
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"

    obj = bpy.data.objects.new("T06_curve_rail", curve_data)
    link(obj)

    mat, nt, bsdf, out = new_material("T06_curve_rail")
    bsdf.inputs["Base Color"].default_value = (0.6, 0.6, 0.65, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.8
    curve_data.materials.append(mat)
    return obj


def make_T07_text_sign():
    """押し出したテキストの看板"""
    txt = bpy.data.curves.new("T07_text_sign", type="FONT")
    txt.body = "STAGE"
    txt.extrude = 0.05
    txt.size = 1.0
    obj = bpy.data.objects.new("T07_text_sign", txt)
    obj.location = (-1.5, 2, 2.0)
    link(obj)

    mat, nt, bsdf, out = new_material("T07_text_sign")
    bsdf.inputs["Base Color"].default_value = (0.9, 0.8, 0.1, 1.0)
    txt.materials.append(mat)
    return obj


def _make_cone_proto():
    """GN(T08)で使う元オブジェクト。隠しておき、単体としては出力させない"""
    bpy.ops.mesh.primitive_cone_add(radius1=0.06, depth=0.2, location=(20, 20, -5))
    proto = bpy.context.active_object
    proto.name = "T08_grass_proto_cone"
    mat, nt, bsdf, out = new_material("T08_grass_proto_cone")
    bsdf.inputs["Base Color"].default_value = (0.1, 0.5, 0.15, 1.0)
    proto.data.materials.append(mat)
    proto.hide_viewport = True
    proto.hide_render = True
    proto.hide_set(True)
    return proto


def make_T08_gn_grass(proto_obj):
    """GN の Instance on Points（Realize無し）で小さな円錐を並べる"""
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(3, -8, 0.001))
    obj = bpy.context.active_object
    obj.name = "T08_gn_grass"
    mat, nt0, bsdf0, out0 = new_material("T08_gn_grass_base")
    bsdf0.inputs["Base Color"].default_value = (0.3, 0.45, 0.2, 1.0)
    obj.data.materials.append(mat)

    ng = bpy.data.node_groups.new("T08_GrassGN", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n_in = ng.nodes.new("NodeGroupInput")
    n_in.location = (-600, 0)
    n_out = ng.nodes.new("NodeGroupOutput")
    n_out.location = (400, 0)

    n_dist = ng.nodes.new("GeometryNodeDistributePointsOnFaces")
    n_dist.location = (-300, 0)
    n_dist.inputs["Density"].default_value = 40.0

    n_objinfo = ng.nodes.new("GeometryNodeObjectInfo")
    n_objinfo.location = (-300, -250)
    n_objinfo.inputs["Object"].default_value = proto_obj
    n_objinfo.transform_space = "RELATIVE"

    n_iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    n_iop.location = (0, 0)

    ng.links.new(n_in.outputs["Geometry"], n_dist.inputs["Mesh"])
    ng.links.new(n_dist.outputs["Points"], n_iop.inputs["Points"])
    ng.links.new(n_objinfo.outputs["Geometry"], n_iop.inputs["Instance"])
    # Group Output にはベースのメッシュ「も」流しつつインスタンスは別経路にすると
    # 検証しづらいので、ここでは「インスタンスを出力する」構成のみにする。
    # (出力に素のメッシュも足す場合は Join Geometry を挟む)
    n_join = ng.nodes.new("GeometryNodeJoinGeometry")
    n_join.location = (200, 0)
    ng.links.new(n_in.outputs["Geometry"], n_join.inputs["Geometry"])
    ng.links.new(n_iop.outputs["Instances"], n_join.inputs["Geometry"])
    ng.links.new(n_join.outputs["Geometry"], n_out.inputs["Geometry"])

    mod = obj.modifiers.new(name="T08_GrassGN", type="NODES")
    mod.node_group = ng
    return obj


def make_T09_collection_inst():
    """コレクションインスタンス（元コレクションはビューレイヤーから除外）"""
    src_coll = bpy.data.collections.new("T09_source_collection")
    bpy.context.scene.collection.children.link(src_coll)

    bpy.ops.mesh.primitive_cube_add(size=0.4, location=(0, 0, 0))
    src_obj = bpy.context.active_object
    src_obj.name = "T09_source_cube"
    # link先をsrc_collのみにする
    for c in list(src_obj.users_collection):
        c.objects.unlink(src_obj)
    src_coll.objects.link(src_obj)

    mat, nt, bsdf, out = new_material("T09_source_cube")
    bsdf.inputs["Base Color"].default_value = (0.8, 0.2, 0.6, 1.0)
    src_obj.data.materials.append(mat)

    # ビューレイヤーから除外する
    view_layer = bpy.context.view_layer
    layer_coll = _find_layer_collection(view_layer.layer_collection, src_coll.name)
    if layer_coll is not None:
        layer_coll.exclude = True

    inst = bpy.data.objects.new("T09_collection_inst", None)
    inst.instance_type = "COLLECTION"
    inst.instance_collection = src_coll
    inst.location = (3, -4, 0.3)
    link(inst)
    return inst


def _find_layer_collection(layer_coll, name):
    if layer_coll.collection.name == name:
        return layer_coll
    for child in layer_coll.children:
        found = _find_layer_collection(child, name)
        if found is not None:
            return found
    return None


def make_T10_hidden_draft():
    """目のアイコンで隠したメッシュ（既定では出力されないのが期待値）"""
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(6, 6, 0.25))
    obj = bpy.context.active_object
    obj.name = "T10_hidden_draft"
    mat, nt, bsdf, out = new_material("T10_hidden_draft")
    bsdf.inputs["Base Color"].default_value = (1.0, 0.0, 0.0, 1.0)
    obj.data.materials.append(mat)
    obj.hide_set(True)  # 目のアイコン(per-view-layer visibility)
    return obj


def make_T10b_monitor_off():
    """hide_viewport=True のメッシュ（同上）"""
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(7.2, 6, 0.25))
    obj = bpy.context.active_object
    obj.name = "T10b_monitor_off"
    mat, nt, bsdf, out = new_material("T10b_monitor_off")
    bsdf.inputs["Base Color"].default_value = (1.0, 0.5, 0.0, 1.0)
    obj.data.materials.append(mat)
    obj.hide_viewport = True  # モニターアイコン(Disable in Viewports)
    return obj


def make_T11_uv2():
    """UVマップ2本。先頭UVは全頂点を[0,0.5]、2本目は[0.5,1]に置き、
    画像ノードはUV Mapノードで2本目を指す"""
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(6, -1, 1.0))
    obj = bpy.context.active_object
    obj.name = "T11_uv2"
    obj.rotation_euler = (math.radians(90), 0, 0)
    mesh = obj.data

    uv1 = mesh.uv_layers[0]
    uv1.name = "UVMap"
    uv2 = mesh.uv_layers.new(name="UVMap2")

    for loop in mesh.loops:
        u0, v0 = uv1.data[loop.index].uv
        # 元の0..1範囲を 0..0.5 / 0.5..1 に押し込む
        uv1.data[loop.index].uv = (u0 * 0.5, v0)
        uv2.data[loop.index].uv = (0.5 + u0 * 0.5, v0)

    img = save_png("T11_uv2_marker", 32, 32, uv2_marker)
    mat, nt, bsdf, out = new_material("T11_uv2")
    uvmap_node = nt.nodes.new("ShaderNodeUVMap")
    uvmap_node.location = (-600, 0)
    uvmap_node.uv_map = "UVMap2"
    tex = add_image_node(nt, img, location=(-300, 0))
    nt.links.new(uvmap_node.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    obj.data.materials.append(mat)
    return obj


def make_T12_tiled():
    """Mappingノードでスケール4倍のタイル床"""
    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(6, -4, 1.0))
    obj = bpy.context.active_object
    obj.name = "T12_tiled"
    obj.rotation_euler = (math.radians(90), 0, 0)

    img = save_png("T12_tiled_marker", 16, 16, checker_tile_marker)

    mat, nt, bsdf, out = new_material("T12_tiled")
    texcoord = nt.nodes.new("ShaderNodeTexCoord")
    texcoord.location = (-900, 0)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-600, 0)
    mapping.inputs["Scale"].default_value = (4.0, 4.0, 4.0)
    nt.links.new(texcoord.outputs["UV"], mapping.inputs["Vector"])
    tex = add_image_node(nt, img, location=(-300, 0))
    tex.extension = "REPEAT"
    nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    obj.data.materials.append(mat)
    return obj


def make_T13_backface_off():
    """use_backface_culling=False の板（両面表示が期待値）"""
    bpy.ops.mesh.primitive_plane_add(size=1.2, location=(6, -7, 1.0))
    obj = bpy.context.active_object
    obj.name = "T13_backface_off"
    obj.rotation_euler = (math.radians(90), 0, 0)
    mat, nt, bsdf, out = new_material("T13_backface_off")
    bsdf.inputs["Base Color"].default_value = (0.2, 0.7, 0.8, 1.0)
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = False
    obj.data.materials.append(mat)
    return obj


def make_T13b_backface_on():
    """use_backface_culling=True の板（片面が期待値）"""
    bpy.ops.mesh.primitive_plane_add(size=1.2, location=(7.6, -7, 1.0))
    obj = bpy.context.active_object
    obj.name = "T13b_backface_on"
    obj.rotation_euler = (math.radians(90), 0, 0)
    mat, nt, bsdf, out = new_material("T13b_backface_on")
    bsdf.inputs["Base Color"].default_value = (0.8, 0.7, 0.2, 1.0)
    if hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = True
    obj.data.materials.append(mat)
    return obj


def make_T14_vertex_color():
    """カラー属性(Color Attribute)をBase Colorに（赤と緑で塗り分け）"""
    bpy.ops.mesh.primitive_plane_add(size=1.5, location=(9, -1, 1.0))
    obj = bpy.context.active_object
    obj.name = "T14_vertex_color"
    obj.rotation_euler = (math.radians(90), 0, 0)
    mesh = obj.data

    vcol = mesh.vertex_colors.new(name="Col")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            loop = mesh.loops[li]
            v = mesh.vertices[loop.vertex_index]
            # X<0 を赤、X>=0 を緑に塗り分け
            if v.co.x < 0:
                vcol.data[li].color = (1.0, 0.05, 0.05, 1.0)
            else:
                vcol.data[li].color = (0.05, 0.9, 0.1, 1.0)

    mat, nt, bsdf, out = new_material("T14_vertex_color")
    vc_node = nt.nodes.new("ShaderNodeVertexColor")
    vc_node.layer_name = "Col"
    vc_node.location = (-400, 0)
    nt.links.new(vc_node.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.append(mat)
    return obj


def make_T15_neg_scale():
    """Xスケール-1の箱"""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(9, -4, 0.5))
    obj = bpy.context.active_object
    obj.name = "T15_neg_scale"
    obj.scale = (-1.0, 1.0, 1.0)
    mat, nt, bsdf, out = new_material("T15_neg_scale")
    bsdf.inputs["Base Color"].default_value = (0.7, 0.3, 0.3, 1.0)
    obj.data.materials.append(mat)
    return obj


def make_T16_edge_trap():
    """line_colorのアルファ=1の材質（輪郭線オフが期待値）"""
    bpy.ops.mesh.primitive_plane_add(size=1.2, location=(9, -7, 1.0))
    obj = bpy.context.active_object
    obj.name = "T16_edge_trap"
    obj.rotation_euler = (math.radians(90), 0, 0)
    mat, nt, bsdf, out = new_material("T16_edge_trap")
    bsdf.inputs["Base Color"].default_value = (0.4, 0.4, 0.9, 1.0)
    if hasattr(mat, "line_color"):
        # Freestyle向けの線color。MMD Toolsの convert_to_mmd_model は
        # このアルファ値だけを見て輪郭線on/offを決めるため「罠」になる
        mat.line_color = (0.0, 0.0, 0.0, 1.0)
    obj.data.materials.append(mat)
    return obj


def make_T17_packed():
    """パックされた画像"""
    bpy.ops.mesh.primitive_plane_add(size=1.2, location=(12, -1, 1.0))
    obj = bpy.context.active_object
    obj.name = "T17_packed"
    obj.rotation_euler = (math.radians(90), 0, 0)

    img = save_png("T17_packed", 16, 16, solid(0.9, 0.9, 0.2, 1.0))
    img.pack()

    mat, nt, bsdf, out = new_material("T17_packed")
    tex = add_image_node(nt, img)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.append(mat)
    return obj


def make_T18_missing():
    """存在しないファイルを参照する画像"""
    bpy.ops.mesh.primitive_plane_add(size=1.2, location=(12, -4, 1.0))
    obj = bpy.context.active_object
    obj.name = "T18_missing"
    obj.rotation_euler = (math.radians(90), 0, 0)

    img = make_missing_image("T18_missing_tex", "//textures/does_not_exist.png")

    mat, nt, bsdf, out = new_material("T18_missing")
    tex = add_image_node(nt, img)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    obj.data.materials.append(mat)
    return obj


def make_T20_child_of_empty():
    """空オブジェクトの子のメッシュ"""
    empty = bpy.data.objects.new("T20_parent_empty", None)
    empty.location = (12, -7, 0.0)
    link(empty)

    bpy.ops.mesh.primitive_cube_add(size=0.6, location=(0, 0, 0.3))
    obj = bpy.context.active_object
    obj.name = "T20_child_of_empty"
    obj.parent = empty
    obj.matrix_parent_inverse = empty.matrix_world.inverted()

    mat, nt, bsdf, out = new_material("T20_child_of_empty")
    bsdf.inputs["Base Color"].default_value = (0.2, 0.2, 0.8, 1.0)
    obj.data.materials.append(mat)
    return empty, obj


def make_T21_shared():
    """2つのオブジェクトで同じ材質 "T21_shared" を共有"""
    mat, nt, bsdf, out = new_material("T21_shared")
    bsdf.inputs["Base Color"].default_value = (0.9, 0.5, 0.1, 1.0)

    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(3, 2, 0.25))
    obj_a = bpy.context.active_object
    obj_a.name = "T21_shared_a"
    obj_a.data.materials.append(mat)

    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(4.2, 2, 0.25))
    obj_b = bpy.context.active_object
    obj_b.name = "T21_shared_b"
    obj_b.data.materials.append(mat)
    return obj_a, obj_b


def make_T22_nonuniform():
    """非一様スケール (2,1,0.5) の箱"""
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(15, -1, 0.25))
    obj = bpy.context.active_object
    obj.name = "T22_nonuniform"
    obj.scale = (2.0, 1.0, 0.5)
    mat, nt, bsdf, out = new_material("T22_nonuniform")
    bsdf.inputs["Base Color"].default_value = (0.3, 0.6, 0.3, 1.0)
    obj.data.materials.append(mat)
    return obj


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------

def main():
    reset_scene()
    build_environment()

    make_T01_floor()
    make_T02_pbr_wall()
    make_T02b_trap()
    make_T03_procedural()
    make_T04_glass()
    make_T05_leaf()
    make_T06_curve_rail()
    make_T07_text_sign()

    proto = _make_cone_proto()
    make_T08_gn_grass(proto)

    make_T09_collection_inst()
    make_T10_hidden_draft()
    make_T10b_monitor_off()
    make_T11_uv2()
    make_T12_tiled()
    make_T13_backface_off()
    make_T13b_backface_on()
    make_T14_vertex_color()
    make_T15_neg_scale()
    make_T16_edge_trap()
    make_T17_packed()
    make_T18_missing()
    # T19: ライトとカメラ(TestCam/TestSun)のみで良い。専用オブジェクトは作らない
    make_T20_child_of_empty()
    make_T21_shared()
    make_T22_nonuniform()

    bpy.context.view_layer.update()

    # 一度保存してから絶対パス参照を相対パスに変換する
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)

    print(f"[make_test_stage] saved: {BLEND_PATH}")
    print(f"[make_test_stage] textures: {TEXTURES_DIR}")


if __name__ == "__main__":
    main()
