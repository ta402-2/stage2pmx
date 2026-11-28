# -*- coding: utf-8 -*-
"""
s2p_scenelib.py
---------------
make_realistic_stage.py / make_big_stage.py が共有する、シーン生成用の小道具。
Blender の中(bpy が使える環境)でだけ import できる。生成物はテストの入力になるだけで、
stage2pmx 本体のコードは一切使わない。

方針:
  - 形は numpy / bmesh で直接作る(bpy.ops を大量に呼ばない。速くて文脈に依存しない)
  - 画像は numpy で作って書き出し、書き出したファイルを読み直して使う
  - すべて決定的(乱数は random.Random(固定シード))
"""

import math
import os

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector


# ---------------------------------------------------------------------------
# 画像
# ---------------------------------------------------------------------------

def make_image_file(name, arr, path, file_format="PNG"):
    """arr: (h, w, 4) float 0..1、行0が画像の「下」(Blenderの向き)。
    path に書き出して、読み直した bpy.types.Image を返す。"""
    h, w = arr.shape[:2]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    is_float = file_format in {"OPEN_EXR", "HDR"}
    img = bpy.data.images.new(name + "__tmp", w, h, alpha=True, float_buffer=is_float)
    img.pixels.foreach_set(np.ascontiguousarray(arr, dtype=np.float32).ravel())
    img.filepath_raw = path
    img.file_format = file_format
    img.save()
    bpy.data.images.remove(img)
    loaded = bpy.data.images.load(path, check_existing=True)
    return loaded


def tex_checker(w, h, cells, c1, c2, line=None, line_w=2):
    """チェッカー(+任意でマス目の線)。色は (r,g,b) 0..1"""
    y, x = np.mgrid[0:h, 0:w]
    cw, ch = w // cells, h // cells
    on = ((x // cw) + (y // ch)) % 2 == 0
    arr = np.zeros((h, w, 4), dtype=np.float32)
    arr[..., :3] = np.where(on[..., None], np.array(c1, dtype=np.float32), np.array(c2, dtype=np.float32))
    arr[..., 3] = 1.0
    if line is not None:
        edge = ((x % cw) < line_w) | ((y % ch) < line_w)
        arr[edge, :3] = np.array(line, dtype=np.float32)
    return arr


def tex_gradient(w, h, c_top, c_bottom, stripes=0):
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    arr = np.zeros((h, w, 4), dtype=np.float32)
    top = np.array(c_top, dtype=np.float32)
    bot = np.array(c_bottom, dtype=np.float32)
    arr[..., :3] = bot[None, None, :] * (1 - y[..., None]) + top[None, None, :] * y[..., None]
    if stripes:
        x = np.arange(w)[None, :]
        s = ((x // max(1, w // stripes)) % 2 == 0)
        arr[..., :3] *= np.where(s, 1.0, 0.7).astype(np.float32)[..., None]
    arr[..., 3] = 1.0
    return arr


def tex_banner_rgba(w, h, color, cut="round"):
    """アルファ付き。cut=round は角丸・中央に穴(透明)を持つ旗の形。"""
    y, x = np.mgrid[0:h, 0:w]
    u = (x + 0.5) / w * 2 - 1
    v = (y + 0.5) / h * 2 - 1
    alpha = np.ones((h, w), dtype=np.float32)
    # 下側を三角に切り欠く(旗のしっぽ)
    alpha[(v < -0.55) & (np.abs(u) < (v + 0.55) * -1.5)] = 0.0
    # 中央に丸い穴
    alpha[(u * u + (v * 1.0) ** 2) < 0.05] = 0.0
    arr = np.zeros((h, w, 4), dtype=np.float32)
    arr[..., :3] = np.array(color, dtype=np.float32)
    arr[..., 3] = alpha
    # 縁に白線
    border = (np.abs(u) > 0.92) | (v > 0.92)
    arr[border & (alpha > 0.5), :3] = 1.0
    return arr


def tex_solid(w, h, rgb, a=1.0):
    arr = np.zeros((h, w, 4), dtype=np.float32)
    arr[..., :3] = np.array(rgb, dtype=np.float32)
    arr[..., 3] = a
    return arr


# ---------------------------------------------------------------------------
# メッシュ
# ---------------------------------------------------------------------------

def mesh_from_bm(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.update()
    return me


def mesh_grid(name, w, h, nx, ny, uv_scale=(1.0, 1.0), z_fn=None):
    """XY平面(法線+Z)に nx*ny マスのグリッド。UVは 0..1 に uv_scale を掛けたもの。
    z_fn(x, y) -> z で高さを付けられる。"""
    xs = np.linspace(-w / 2, w / 2, nx + 1, dtype=np.float32)
    ys = np.linspace(-h / 2, h / 2, ny + 1, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    gz = np.zeros_like(gx) if z_fn is None else z_fn(gx, gy).astype(np.float32)
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a = idx[:-1, :-1].ravel()
    b = idx[:-1, 1:].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[1:, :-1].ravel()
    # 反時計回り(+Z向き)
    quads = np.stack([a, b, c, d], axis=1)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    nq = len(quads)
    me.loops.add(nq * 4)
    me.polygons.add(nq)
    me.loops.foreach_set("vertex_index", quads.ravel())
    me.polygons.foreach_set("loop_start", np.arange(0, nq * 4, 4, dtype=np.int32))
    me.update(calc_edges=True)
    uvl = me.uv_layers.new(name="UVMap")
    u = (verts[quads.ravel(), 0] - (-w / 2)) / w * uv_scale[0]
    v = (verts[quads.ravel(), 1] - (-h / 2)) / h * uv_scale[1]
    uvl.data.foreach_set("uv", np.stack([u, v], axis=1).astype(np.float32).ravel())
    return me


def bm_new():
    bm = bmesh.new()
    bm.loops.layers.uv.verify()
    return bm


def bm_cube(size=(1.0, 1.0, 1.0), offset=(0.0, 0.0, 0.0)):
    bm = bm_new()
    bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if any(offset):
        bmesh.ops.translate(bm, vec=Vector(offset), verts=bm.verts)
    return bm


def bm_cylinder(radius=0.5, depth=1.0, segments=24, rings=1, cap=True, radius2=None, offset=(0, 0, 0)):
    bm = bm_new()
    r2 = radius if radius2 is None else radius2
    bmesh.ops.create_cone(bm, cap_ends=cap, cap_tris=False, segments=segments, radius1=radius, radius2=r2,
                          depth=depth, calc_uvs=True)
    if rings > 1:
        edges = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) > depth * 0.5]
        bmesh.ops.subdivide_edges(bm, edges=edges, cuts=rings - 1, use_grid_fill=False)
    if any(offset):
        bmesh.ops.translate(bm, vec=Vector(offset), verts=bm.verts)
    return bm


def bm_sphere(radius=0.5, u=32, v=16):
    bm = bm_new()
    bmesh.ops.create_uvsphere(bm, u_segments=u, v_segments=v, radius=radius, calc_uvs=True)
    return bm


def bm_steps(n=12, width=6.0, run=0.35, rise=0.18):
    """階段。各段を直方体として作る(段ごとに閉じた立体)。"""
    bm = bm_new()
    for i in range(n):
        ret = bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
        verts = ret["verts"]
        bmesh.ops.scale(bm, vec=Vector((width, run, rise * (i + 1))), verts=verts)
        bmesh.ops.translate(bm, vec=Vector((0.0, i * run, rise * (i + 1) / 2.0)), verts=verts)
    return bm


def shade_smooth(me, smooth=True):
    try:
        for p in me.polygons:
            p.use_smooth = smooth
    except Exception:
        pass


def add_vertex_color(me, name, fn, float_color=True):
    """fn(co: np.ndarray(N,3)) -> (N,4) を各ループへ"""
    attr = me.color_attributes.new(name=name, type="FLOAT_COLOR" if float_color else "BYTE_COLOR", domain="CORNER")
    n_loops = len(me.loops)
    vi = np.empty(n_loops, dtype=np.int32)
    me.loops.foreach_get("vertex_index", vi)
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)[vi]
    cols = np.asarray(fn(co), dtype=np.float32).reshape(-1, 4)
    attr.data.foreach_set("color", cols.ravel())
    return attr


# ---------------------------------------------------------------------------
# マテリアル
# ---------------------------------------------------------------------------

def _mat_base(name):
    mat = bpy.data.materials.new(name)
    if hasattr(mat, "use_nodes"): mat.use_nodes = True   # 6.0 で属性ごと削除予定
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (500, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (200, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def set_blend(mat, mode="BLEND", culling=None):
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
    if culling is not None and hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = culling


def mat_flat(name, color, roughness=0.5, metallic=0.0, alpha=1.0, emission=None, emission_strength=1.0,
             culling=None, transmission=None):
    mat, nt, bsdf, _ = _mat_base(name)
    bsdf.inputs["Base Color"].default_value = (*color[:3], 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        set_blend(mat, "BLEND")
    if emission is not None:
        for key in ("Emission Color", "Emission"):
            if key in bsdf.inputs:
                bsdf.inputs[key].default_value = (*emission[:3], 1.0)
                break
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    if transmission is not None:
        key = "Transmission Weight" if "Transmission Weight" in bsdf.inputs else "Transmission"
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = transmission
    if culling is not None and hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = culling
    return mat


def mat_emission_flat(name, color, strength=5.0):
    """Emission シェーダー直結(Principled ではない構成)"""
    mat = bpy.data.materials.new(name)
    if hasattr(mat, "use_nodes"): mat.use_nodes = True   # 6.0 で属性ごと削除予定
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color[:3], 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def _image_node(nt, image, loc=(-400, 0), non_color=False, extension=None):
    node = nt.nodes.new("ShaderNodeTexImage")
    node.image = image
    node.location = loc
    if extension:
        node.extension = extension
    if non_color:
        try:
            image.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
    return node


def mat_image(name, image, roughness=0.5, metallic=0.0, mapping=None, uv_map=None, alpha_from_image=False,
              blend_mode="CLIP", extension=None, culling=None, emission_image=False, emission_strength=1.0):
    """image を Base Color に直結。mapping=(loc, rot, scale) があれば TexCoord→Mapping→Image。
    emission_image=True なら Principled の Emission Color にも同じ画像を繋ぐ。"""
    mat, nt, bsdf, _ = _mat_base(name)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    tex = _image_node(nt, image, extension=extension)
    vec_src = None
    if uv_map:
        n = nt.nodes.new("ShaderNodeUVMap")
        n.uv_map = uv_map
        n.location = (-900, 0)
        vec_src = n.outputs["UV"]
    if mapping is not None:
        if vec_src is None:
            tc = nt.nodes.new("ShaderNodeTexCoord")
            tc.location = (-1100, 0)
            vec_src = tc.outputs["UV"]
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.location = (-700, 0)
        loc, rot, scl = mapping
        mp.inputs["Location"].default_value = loc
        mp.inputs["Rotation"].default_value = rot
        mp.inputs["Scale"].default_value = scl
        nt.links.new(vec_src, mp.inputs["Vector"])
        vec_src = mp.outputs["Vector"]
    if vec_src is not None:
        nt.links.new(vec_src, tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if alpha_from_image:
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        set_blend(mat, blend_mode)
    if emission_image:
        key = "Emission Color" if "Emission Color" in bsdf.inputs else "Emission"
        nt.links.new(tex.outputs["Color"], bsdf.inputs[key])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    if culling is not None and hasattr(mat, "use_backface_culling"):
        mat.use_backface_culling = culling
    return mat


def mat_emission_image(name, image, strength=2.0):
    """Emission シェーダーの Color に画像(LEDスクリーン)"""
    mat = bpy.data.materials.new(name)
    if hasattr(mat, "use_nodes"): mat.use_nodes = True   # 6.0 で属性ごと削除予定
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    em = nt.nodes.new("ShaderNodeEmission")
    em.location = (150, 0)
    em.inputs["Strength"].default_value = strength
    tex = _image_node(nt, image)
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def mat_procedural(name, kind="noise_metal", metallic=0.0, roughness=0.4):
    """画像1枚にならない材質(Cycles でベイクが必要になるもの)"""
    mat, nt, bsdf, _ = _mat_base(name)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if kind == "noise_metal":
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 12.0
        noise.inputs["Detail"].default_value = 6.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (0.18, 0.19, 0.22, 1.0)
        ramp.color_ramp.elements[1].color = (0.62, 0.64, 0.70, 1.0)
        nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    elif kind == "brushed":
        wave = nt.nodes.new("ShaderNodeTexWave")
        wave.inputs["Scale"].default_value = 30.0
        wave.inputs["Distortion"].default_value = 4.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (0.55, 0.42, 0.12, 1.0)
        ramp.color_ramp.elements[1].color = (0.95, 0.80, 0.30, 1.0)
        nt.links.new(wave.outputs["Color"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    elif kind == "voronoi":
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.inputs["Scale"].default_value = 6.0
        nt.links.new(vor.outputs["Color"], bsdf.inputs["Base Color"])
    elif kind == "brick":
        br = nt.nodes.new("ShaderNodeTexBrick")
        br.inputs["Color1"].default_value = (0.55, 0.18, 0.12, 1.0)
        br.inputs["Color2"].default_value = (0.40, 0.12, 0.08, 1.0)
        nt.links.new(br.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def mat_mix_images(name, img_a, img_b, fac=0.5):
    """画像2枚の合成(MixRGB)→ Base Color。1枚の画像として拾えないのでベイクが要る"""
    mat, nt, bsdf, _ = _mat_base(name)
    ta = _image_node(nt, img_a, loc=(-700, 150))
    tb = _image_node(nt, img_b, loc=(-700, -150))
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["Factor"].default_value = fac
    mix.location = (-300, 0)
    nt.links.new(ta.outputs["Color"], mix.inputs["A"])
    nt.links.new(tb.outputs["Color"], mix.inputs["B"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    return mat


def mat_vertex_color(name, layer, emission=False, strength=1.5):
    mat, nt, bsdf, _ = _mat_base(name)
    vc = nt.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = layer
    vc.location = (-300, 0)
    nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    if emission:
        key = "Emission Color" if "Emission Color" in bsdf.inputs else "Emission"
        nt.links.new(vc.outputs["Color"], bsdf.inputs[key])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def mat_node_group(name, c1=(0.9, 0.2, 0.2), c2=(0.1, 0.1, 0.5)):
    """ノードグループ(チェッカー)経由の Base Color"""
    ng = bpy.data.node_groups.new(name + "_Group", "ShaderNodeTree")
    ng.interface.new_socket(name="Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    gout = ng.nodes.new("NodeGroupOutput")
    chk = ng.nodes.new("ShaderNodeTexChecker")
    chk.inputs["Scale"].default_value = 8.0
    chk.inputs["Color1"].default_value = (*c1, 1.0)
    chk.inputs["Color2"].default_value = (*c2, 1.0)
    ng.links.new(chk.outputs["Color"], gout.inputs["Color"])
    mat, nt, bsdf, _ = _mat_base(name)
    grp = nt.nodes.new("ShaderNodeGroup")
    grp.node_tree = ng
    grp.location = (-300, 0)
    nt.links.new(grp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


# ---------------------------------------------------------------------------
# オブジェクト / コレクション
# ---------------------------------------------------------------------------

def new_collection(name, parent=None):
    coll = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(coll)
    return coll


def find_layer_collection(layer_coll, name):
    if layer_coll.collection.name == name:
        return layer_coll
    for child in layer_coll.children:
        found = find_layer_collection(child, name)
        if found is not None:
            return found
    return None


def add_obj(name, data, coll, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), parent=None, materials=()):
    obj = bpy.data.objects.new(name, data)
    coll.objects.link(obj)
    obj.location = loc
    obj.rotation_euler = rot
    obj.scale = scale
    if parent is not None:
        obj.parent = parent
        # 親の変形をそのまま足す(=ローカル座標として配置する)
    if data is not None and hasattr(data, "materials"):
        for m in materials:
            data.materials.append(m)
    return obj


def add_empty(name, coll, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), parent=None, display="PLAIN_AXES"):
    e = bpy.data.objects.new(name, None)
    e.empty_display_type = display
    coll.objects.link(e)
    e.location = loc
    e.rotation_euler = rot
    e.scale = scale
    if parent is not None:
        e.parent = parent
    return e


def add_curve(name, points, coll, bevel=0.04, closed=False, materials=(), loc=(0, 0, 0), rot=(0, 0, 0),
              scale=(1, 1, 1), kind="POLY", parent=None, bevel_res=2):
    cu = bpy.data.curves.new(name, type="CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = bevel
    cu.bevel_resolution = bevel_res
    cu.fill_mode = "FULL"
    sp = cu.splines.new(kind)
    if kind == "POLY":
        sp.points.add(len(points) - 1)
        for p, co in zip(sp.points, points):
            p.co = (co[0], co[1], co[2], 1.0)
    else:
        sp.bezier_points.add(len(points) - 1)
        for bp, co in zip(sp.bezier_points, points):
            bp.co = co
            bp.handle_left_type = "AUTO"
            bp.handle_right_type = "AUTO"
    sp.use_cyclic_u = closed
    for m in materials:
        cu.materials.append(m)
    obj = bpy.data.objects.new(name, cu)
    coll.objects.link(obj)
    obj.location = loc
    obj.rotation_euler = rot
    obj.scale = scale
    if parent is not None:
        obj.parent = parent
    return obj


def add_text(name, body, coll, size=1.0, extrude=0.05, materials=(), loc=(0, 0, 0), rot=(0, 0, 0), align="CENTER"):
    tx = bpy.data.curves.new(name, type="FONT")
    tx.body = body
    tx.size = size
    tx.extrude = extrude
    tx.align_x = align
    for m in materials:
        tx.materials.append(m)
    obj = bpy.data.objects.new(name, tx)
    coll.objects.link(obj)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def add_array(obj, count=4, offset=(0, 0, 1.0), relative=False):
    mod = obj.modifiers.new("Array", "ARRAY")
    mod.count = count
    if relative:
        mod.use_relative_offset = True
        mod.relative_offset_displace = offset
        mod.use_constant_offset = False
    else:
        mod.use_relative_offset = False
        mod.use_constant_offset = True
        mod.constant_offset_displace = offset
    return mod


def build_gn_instancer(name, proto_obj, count=12, line_offset=(0.8, 0.0, 0.0), tilt=0.0, scale=1.0):
    """メッシュの線(Mesh Line)の各点にオブジェクトをインスタンス(実体化しない)。元のメッシュも出力に残す。"""
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n_in = ng.nodes.new("NodeGroupInput")
    n_out = ng.nodes.new("NodeGroupOutput")
    n_line = ng.nodes.new("GeometryNodeMeshLine")
    n_line.inputs["Count"].default_value = count
    n_line.inputs["Offset"].default_value = line_offset
    n_info = ng.nodes.new("GeometryNodeObjectInfo")
    n_info.inputs["Object"].default_value = proto_obj
    n_info.transform_space = "ORIGINAL"
    n_iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    n_iop.inputs["Rotation"].default_value = (tilt, 0.0, 0.0)
    n_iop.inputs["Scale"].default_value = (scale, scale, scale)
    n_join = ng.nodes.new("GeometryNodeJoinGeometry")
    ng.links.new(n_line.outputs["Mesh"], n_iop.inputs["Points"])
    ng.links.new(n_info.outputs["Geometry"], n_iop.inputs["Instance"])
    ng.links.new(n_in.outputs["Geometry"], n_join.inputs["Geometry"])
    ng.links.new(n_iop.outputs["Instances"], n_join.inputs["Geometry"])
    ng.links.new(n_join.outputs["Geometry"], n_out.inputs["Geometry"])
    return ng


def add_gn_modifier(obj, ng):
    mod = obj.modifiers.new(ng.name, "NODES")
    mod.node_group = ng
    return mod


def point_at(obj, target):
    direction = Vector(target) - Vector(obj.location)
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def add_camera_and_sun(coll, cam_loc=(30.0, -34.0, 16.0), look_at=(0.0, 0.0, 3.0)):
    """テスト共通: カメラ "TestCam" と太陽光 "TestSun"(PMXに入らない情報として扱われる)"""
    cam_data = bpy.data.cameras.new("TestCam")
    cam = bpy.data.objects.new("TestCam", cam_data)
    coll.objects.link(cam)
    cam.location = cam_loc
    point_at(cam, look_at)
    bpy.context.scene.camera = cam
    sun_data = bpy.data.lights.new("TestSun", type="SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("TestSun", sun_data)
    coll.objects.link(sun)
    sun.location = (0, 0, 20)
    sun.rotation_euler = (math.radians(55), 0, math.radians(35))
    return cam, sun


def count_scene_vertices(depsgraph=None):
    """評価後の頂点数の概算(メッシュのみ、インスタンス込み)"""
    dg = depsgraph or bpy.context.evaluated_depsgraph_get()
    total = 0
    for inst in dg.object_instances:
        o = inst.object
        if o.type != "MESH":
            continue
        try:
            total += len(o.data.vertices)
        except Exception:
            pass
    return total
