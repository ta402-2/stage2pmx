# -*- coding: utf-8 -*-
"""
make_live.py  --  ライブ・クラブステージ（変換ツールの初見テスト用）を作る

使い方:
  <Blender> -b --factory-startup -P make_live.py -- <出力フォルダ>

出力:
  <出力フォルダ>/live.blend        本体
  <出力フォルダ>/wedge_lib.blend   リンク元（フロアモニターのコレクション）
  <出力フォルダ>/textures/*.png    スクリプトで生成した画像
  <出力フォルダ>/manifest.json     制作者が知っている「正解」（出る/出ない、材質、数など）

Blender 4.2 LTS / 5.x の両方で動く（API の違いは hasattr / try で分岐）。
"""
import bpy
import bmesh
import sys
import os
import json
import math
import warnings

import numpy as np
from mathutils import Vector, Matrix, Euler

warnings.filterwarnings("ignore")

ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(ARGV[0] if ARGV else os.path.join(os.getcwd(), "live_out"))
TEX = os.path.join(OUT, "textures")
os.makedirs(TEX, exist_ok=True)
LIB_PATH = os.path.join(OUT, "wedge_lib.blend")
BLEND_PATH = os.path.join(OUT, "live.blend")
BV = bpy.app.version
BV_STR = bpy.app.version_string

NOTES = []          # manifest.notes に入れる補足
ROWS = []           # manifest.objects の元
STATE = {}          # 作りながら貯める情報（枚数など）


# ----------------------------------------------------------------------------
# 小道具
# ----------------------------------------------------------------------------
def lin2s(c):
    c = max(0.0, min(1.0, float(c)))
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1 / 2.4)) - 0.055


def rgb_pair(rgb):
    return [round(float(x), 4) for x in rgb], [round(lin2s(x), 4) for x in rgb]


def A_color(rgb):
    lin, srgb = rgb_pair(rgb)
    return {"type": "color", "rgb": lin, "rgb_srgb": srgb}


def A_proc(rgb):
    lin, srgb = rgb_pair(rgb)
    return {"type": "procedural", "dominant_rgb": lin, "dominant_rgb_srgb": srgb}


def A_trans(alpha, rgb):
    lin, srgb = rgb_pair(rgb)
    return {"type": "transparent", "alpha": alpha, "rgb": lin, "rgb_srgb": srgb}


def A_emit(rgb):
    lin, srgb = rgb_pair(rgb)
    return {"type": "emission", "rgb": lin, "rgb_srgb": srgb}


def A_image(fn):
    return {"type": "image", "image": fn}


def A_alpha_image(fn):
    return {"type": "alpha_image", "image": fn}


def A_none():
    return {"type": "none"}


def reg(obj, technique, export, why, appearance, material=None, instances=None, **extra):
    """manifest の1行ぶんを予約する（数値は最後に実体から計算する）"""
    ROWS.append(dict(obj=obj, technique=technique, export=export, why=why,
                     appearance=appearance, material=material, instances=instances, extra=extra))


def new_coll(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(c)
    return c


def set_xform(obj, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    obj.location = loc
    obj.rotation_euler = Euler(rot)
    obj.scale = scale


def aim_euler(loc, target):
    """-Z 軸を target に向ける回転（ライト・カメラ・パーカンの向き）"""
    d = Vector(target) - Vector(loc)
    return d.to_track_quat('-Z', 'Y').to_euler()


def parent_plain(child, parent):
    """親の変換を子のローカル値に足す（Ctrl+P の逆行列補正はしない普通の親子）"""
    child.parent = parent
    child.matrix_parent_inverse = Matrix.Identity(4)


# ----------------------------------------------------------------------------
# メッシュ小道具（bmesh）
# ----------------------------------------------------------------------------
def bm_new():
    bm = bmesh.new()
    bm.loops.layers.uv.new("UVMap")
    return bm


def _xf(loc, rot, scale=(1, 1, 1)):
    R = Euler(rot).to_matrix().to_4x4() if rot else Matrix.Identity(4)
    return Matrix.Translation(loc) @ R @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))


def bm_box(bm, size, center=(0, 0, 0), rot=None):
    r = bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
    bmesh.ops.transform(bm, matrix=_xf(center, rot, size), verts=r['verts'])


def bm_cyl(bm, r1, r2, depth, segs=16, center=(0, 0, 0), rot=None, cap=True):
    r = bmesh.ops.create_cone(bm, cap_ends=cap, cap_tris=False, segments=segs,
                              radius1=r1, radius2=r2, depth=depth, calc_uvs=True)
    bmesh.ops.transform(bm, matrix=_xf(center, rot), verts=r['verts'])


def bm_ico(bm, radius, sub, center=(0, 0, 0)):
    r = bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=radius, calc_uvs=True)
    bmesh.ops.transform(bm, matrix=_xf(center, None), verts=r['verts'])


def bm_uvsphere(bm, radius, us, vs, center=(0, 0, 0), scale=(1, 1, 1)):
    r = bmesh.ops.create_uvsphere(bm, u_segments=us, v_segments=vs, radius=radius, calc_uvs=True)
    bmesh.ops.transform(bm, matrix=_xf(center, None, scale), verts=r['verts'])


def bm_plane(bm, w, h, center=(0, 0, 0), rot=None):
    uv = bm.loops.layers.uv.active
    vs = [bm.verts.new((-w / 2, -h / 2, 0)), bm.verts.new((w / 2, -h / 2, 0)),
          bm.verts.new((w / 2, h / 2, 0)), bm.verts.new((-w / 2, h / 2, 0))]
    f = bm.faces.new(vs)
    for loop, t in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop[uv].uv = t
    bmesh.ops.transform(bm, matrix=_xf(center, rot), verts=vs)


def bm_tube(bm, p0, p1, radius, sides=6, rings=1, caps=True):
    p0 = Vector(p0)
    p1 = Vector(p1)
    d = p1 - p0
    z = d.normalized()
    up = Vector((0, 0, 1)) if abs(z.z) < 0.99 else Vector((1, 0, 0))
    x = z.cross(up).normalized()
    y = z.cross(x)
    ring = []
    for k in range(rings + 1):
        c = p0 + d * (k / rings)
        ring.append([bm.verts.new(c + (x * math.cos(2 * math.pi * i / sides) +
                                       y * math.sin(2 * math.pi * i / sides)) * radius)
                     for i in range(sides)])
    for k in range(rings):
        a, b = ring[k], ring[k + 1]
        for i in range(sides):
            j = (i + 1) % sides
            bm.faces.new((a[i], a[j], b[j], b[i]))
    if caps:
        bm.faces.new(ring[0][::-1])
        bm.faces.new(ring[-1])


def finish_mesh(name, bm, coll, mat=None, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1),
                smooth=True, recalc=True):
    if recalc:
        bm.normal_update()
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        me.shade_smooth()
    else:
        me.shade_flat()
    me.update()
    obj = bpy.data.objects.new(name, me)
    coll.objects.link(obj)
    if mat is not None:
        me.materials.append(mat)
    set_xform(obj, loc, rot, scale)
    return obj


def grid_mesh(name, sx, sy, nx, ny, zfunc=None, uv_names=("UVMap",)):
    """XY 平面の格子（pydata）。UV は 0..1 を全面に（2枚目以降は上下反転）"""
    xs = np.linspace(-sx / 2, sx / 2, nx + 1)
    ys = np.linspace(-sy / 2, sy / 2, ny + 1)
    X, Y = np.meshgrid(xs, ys)
    Z = zfunc(X, Y) if zfunc else np.zeros_like(X)
    verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    faces = np.stack([idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(),
                      idx[1:, 1:].ravel(), idx[1:, :-1].ravel()], axis=1)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    loop_vi = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", loop_vi)
    u = (verts[loop_vi, 0] + sx / 2) / sx
    v = (verts[loop_vi, 1] + sy / 2) / sy
    for i, un in enumerate(uv_names):
        layer = me.uv_layers.new(name=un)
        uvv = np.stack([u, v if i == 0 else 1.0 - v], axis=1).astype(np.float32)
        layer.data.foreach_set("uv", uvv.ravel())
    return me, verts


# ----------------------------------------------------------------------------
# 画像（スクリプト内で生成。模様で区別できるようにする）
# ----------------------------------------------------------------------------
def save_image(name, arr, alpha=False):
    h, w, _ = arr.shape
    img = bpy.data.images.new(name, w, h, alpha=alpha)
    img.pixels.foreach_set(np.ascontiguousarray(arr, dtype=np.float32).reshape(-1))
    img.filepath_raw = os.path.join(TEX, name)
    img.file_format = 'PNG'
    img.save()
    return img


def _mg(w, h):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return xx / (w - 1), yy / (h - 1)      # v=0 が下（Blender の画像は下から）


def _rgba(col):
    h, w, _ = col.shape
    out = np.ones((h, w, 4), dtype=np.float32)
    out[..., :3] = np.clip(col, 0, 1)
    return out


def tex_led_main():
    w, h = 1024, 512
    u, v = _mg(w, h)
    t = np.clip(0.65 * u + 0.35 * v, 0, 1)[..., None]
    c0 = np.array([0.95, 0.10, 0.65], np.float32)
    c1 = np.array([0.05, 0.80, 1.00], np.float32)
    col = c0 * (1 - t) + c1 * t
    d = np.hypot((u - 0.5) * 2.0, (v - 0.55))
    ring = np.sin(d * 38.0) > 0.75
    col[ring] = col[ring] * 0.35 + 0.65
    nb = 40
    bi = np.floor(u * nb).astype(int)
    hh = 0.06 + 0.24 * np.abs(np.sin(bi * 1.7 + np.cos(bi * 0.9) * 2.0))
    bars = (v < hh) & (((u * nb) % 1.0) < 0.80)
    col[bars] = (1.0, 1.0, 1.0)
    col[(u < 0.08) & (v > 0.86)] = (1.0, 0.1, 0.1)       # 左上=赤（向き確認用）
    col[(u > 0.92) & (v > 0.86)] = (1.0, 0.9, 0.1)       # 右上=黄
    return save_image("led_main.png", _rgba(col))


def tex_led_side():
    w, h = 256, 512
    u, v = _mg(w, h)
    stripe = (np.floor((u * 6 + v * 10)) % 2).astype(np.float32)[..., None]
    a = np.array([1.0, 0.55, 0.05], np.float32)
    b = np.array([0.25, 0.05, 0.45], np.float32)
    col = a * stripe + b * (1 - stripe)
    chev = np.abs(u - 0.5) * 1.2 + 0.12 * np.floor(v * 5)
    col[(np.abs((v * 5) % 1.0 - chev % 1.0) < 0.05)] = (1, 1, 1)
    return save_image("led_side.png", _rgba(col))


def tex_floor_tile():
    w = h = 512
    u, v = _mg(w, h)
    cx = (np.floor(u * 2) + np.floor(v * 2)) % 2
    a = np.array([0.55, 0.62, 0.66], np.float32)
    b = np.array([0.10, 0.45, 0.50], np.float32)
    col = a * cx[..., None] + b * (1 - cx[..., None])
    lu, lv = (u * 2) % 1.0, (v * 2) % 1.0
    dia = (np.abs(lu - 0.5) + np.abs(lv - 0.5)) < 0.22
    col[dia] = col[dia] * 0.3 + 0.7 * np.array([1.0, 0.95, 0.8], np.float32)
    col[(lu < 0.08) & (lv > 0.9)] = (0.9, 0.1, 0.1)       # タイル左上の赤点
    col[(lu < 0.012) | (lv < 0.012)] = (0.02, 0.02, 0.02)  # 目地
    return save_image("floor_tile.png", _rgba(col))


def tex_deck_planks():
    w = h = 512
    u, v = _mg(w, h)
    row = np.floor(v * 8).astype(int)
    shade = 0.55 + 0.35 * np.abs(np.sin(row * 2.3 + 0.7))
    col = np.stack([0.50 * shade, 0.30 * shade, 0.14 * shade], axis=-1).astype(np.float32)
    joint = np.floor(u * 3 + (row % 3) * 0.37)
    col *= (0.85 + 0.15 * np.sin(joint * 5.1))[..., None]
    col[((v * 8) % 1.0) < 0.05] = (0.05, 0.03, 0.02)
    col[(np.abs(((u * 3 + (row % 3) * 0.37) % 1.0)) < 0.012)] = (0.05, 0.03, 0.02)
    return save_image("deck_planks.png", _rgba(col))


def tex_grille():
    w = h = 256
    u, v = _mg(w, h)
    col = np.ones((h, w, 3), np.float32) * 0.045
    n = 12
    cu, cv = (u * n) % 1.0, (v * n) % 1.0
    dots = np.hypot(cu - 0.5, cv - 0.5) < 0.28
    col[dots] = (0.55, 0.57, 0.6)
    border = (u < 0.03) | (u > 0.97) | (v < 0.03) | (v > 0.97)
    col[border] = (0.9, 0.55, 0.1)
    return save_image("grille.png", _rgba(col))


def tex_banner_alpha():
    w = h = 512
    u, v = _mg(w, h)
    x, y = (u - 0.5) * 2, (v - 0.5) * 2
    r = np.hypot(x, y)
    th = np.arctan2(y, x)
    rad = 0.30 + 0.62 * np.abs(np.cos(2.5 * (th - np.pi / 2))) ** 3.0
    mask = np.clip((rad - r) / 0.03, 0, 1)
    out = np.zeros((h, w, 4), np.float32)
    g = np.clip(v, 0, 1)
    out[..., 0] = 1.0
    out[..., 1] = 0.55 + 0.4 * g
    out[..., 2] = 0.05 + 0.15 * g
    inner = r < 0.22
    out[inner, :3] = (0.9, 0.05, 0.35)
    out[..., 3] = mask
    return save_image("banner_alpha.png", out, alpha=True)


# ----------------------------------------------------------------------------
# マテリアル小道具
# ----------------------------------------------------------------------------
def rgba(c):
    return (c[0], c[1], c[2], 1.0)


def mat_new(name):
    m = bpy.data.materials.new(name)
    if hasattr(m, "use_nodes"): m.use_nodes = True   # 6.0 で属性ごと削除予定
    return m


def PBSDF(m):
    return m.node_tree.nodes["Principled BSDF"]


def mat_color(name, rgb, rough=0.5, metal=0.0):
    m = mat_new(name)
    b = PBSDF(m)
    b.inputs['Base Color'].default_value = rgba(rgb)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    return m


def mat_emission(name, rgb, strength=4.0):
    m = mat_new(name)
    nt = m.node_tree
    nt.nodes.clear()
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = rgba(rgb)
    em.inputs['Strength'].default_value = strength
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    return m


def _tex_node(nt, image, uvmap=None, interp='Linear'):
    tn = nt.nodes.new('ShaderNodeTexImage')
    tn.image = image
    tn.interpolation = interp
    if uvmap:
        uvn = nt.nodes.new('ShaderNodeUVMap')
        uvn.uv_map = uvmap
        nt.links.new(uvn.outputs['UV'], tn.inputs['Vector'])
    return tn


def mat_image(name, image, rough=0.6, uvmap=None, metal=0.0):
    m = mat_new(name)
    nt = m.node_tree
    tn = _tex_node(nt, image, uvmap)
    nt.links.new(tn.outputs['Color'], PBSDF(m).inputs['Base Color'])
    PBSDF(m).inputs['Roughness'].default_value = rough
    PBSDF(m).inputs['Metallic'].default_value = metal
    return m


def mat_image_emission_shader(name, image, strength=3.0):
    """LED スクリーンの定番: 画像 → Emission シェーダ → 出力（Principled を使わない）"""
    m = mat_new(name)
    nt = m.node_tree
    nt.nodes.clear()
    tn = _tex_node(nt, image, interp='Closest')
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Strength'].default_value = strength
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(tn.outputs['Color'], em.inputs['Color'])
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    return m


def mat_image_principled_emissive(name, image, strength=1.5):
    """Principled の Base Color と Emission Color に同じ画像を挿す（こちらも定番）"""
    m = mat_new(name)
    nt = m.node_tree
    b = PBSDF(m)
    tn = _tex_node(nt, image)
    nt.links.new(tn.outputs['Color'], b.inputs['Base Color'])
    nt.links.new(tn.outputs['Color'], b.inputs['Emission Color'])
    b.inputs['Emission Strength'].default_value = strength
    b.inputs['Roughness'].default_value = 0.4
    return m


def _blend_alpha(m):
    if hasattr(m, "blend_method"):
        m.blend_method = 'BLEND'
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = 'BLENDED'
    if hasattr(m, "use_backface_culling"):
        m.use_backface_culling = False


def mat_alpha_image(name, image):
    m = mat_new(name)
    nt = m.node_tree
    b = PBSDF(m)
    tn = _tex_node(nt, image)
    nt.links.new(tn.outputs['Color'], b.inputs['Base Color'])
    nt.links.new(tn.outputs['Alpha'], b.inputs['Alpha'])
    b.inputs['Roughness'].default_value = 0.8
    _blend_alpha(m)
    return m


def mat_translucent(name, rgb, alpha, emission=0.0):
    m = mat_new(name)
    b = PBSDF(m)
    b.inputs['Base Color'].default_value = rgba(rgb)
    b.inputs['Alpha'].default_value = alpha
    b.inputs['Roughness'].default_value = 0.9
    if emission > 0:
        b.inputs['Emission Color'].default_value = rgba(rgb)
        b.inputs['Emission Strength'].default_value = emission
    _blend_alpha(m)
    return m


def mat_glass(name, rgb):
    m = mat_new(name)
    b = PBSDF(m)
    b.inputs['Base Color'].default_value = rgba(rgb)
    b.inputs['Roughness'].default_value = 0.03
    b.inputs['IOR'].default_value = 1.45
    key = 'Transmission Weight' if 'Transmission Weight' in b.inputs else 'Transmission'
    b.inputs[key].default_value = 1.0
    return m


def mat_volume_only(name, density):
    m = mat_new(name)
    nt = m.node_tree
    nt.nodes.clear()
    pv = nt.nodes.new('ShaderNodeVolumePrincipled')
    pv.inputs['Density'].default_value = density
    pv.inputs['Color'].default_value = (0.8, 0.85, 1.0, 1.0)
    try:
        pv.inputs['Anisotropy'].default_value = 0.5
    except Exception:
        pass
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(pv.outputs['Volume'], out.inputs['Volume'])     # Surface は繋がない
    return m


def mat_proc_metal(name, ramp_a, ramp_b, scale, metal=1.0, rough=0.35):
    m = mat_new(name)
    nt = m.node_tree
    b = PBSDF(m)
    nz = nt.nodes.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = scale
    nz.inputs['Detail'].default_value = 10.0
    nz.inputs['Roughness'].default_value = 0.65
    cr = nt.nodes.new('ShaderNodeValToRGB')
    cr.color_ramp.elements[0].color = rgba(ramp_a)
    cr.color_ramp.elements[1].color = rgba(ramp_b)
    bump = nt.nodes.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = 0.15
    nt.links.new(nz.outputs['Fac'], cr.inputs['Fac'])
    nt.links.new(cr.outputs['Color'], b.inputs['Base Color'])
    nt.links.new(nz.outputs['Fac'], bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], b.inputs['Normal'])
    b.inputs['Metallic'].default_value = metal
    b.inputs['Roughness'].default_value = rough
    return m


def mean_rgb(a, b):
    return tuple((x + y) / 2 for x, y in zip(a, b))


# --- シェーダのノードグループ
def ng_painted_metal():
    ng = bpy.data.node_groups.new("NG_PaintedMetal", "ShaderNodeTree")
    it = ng.interface
    s = it.new_socket("Base Color", in_out='INPUT', socket_type='NodeSocketColor')
    s.default_value = (0.5, 0.5, 0.5, 1.0)
    s = it.new_socket("Metallic", in_out='INPUT', socket_type='NodeSocketFloat')
    s.default_value = 0.0
    s = it.new_socket("Roughness", in_out='INPUT', socket_type='NodeSocketFloat')
    s.default_value = 0.5
    it.new_socket("BSDF", in_out='OUTPUT', socket_type='NodeSocketShader')
    gi = ng.nodes.new('NodeGroupInput')
    go = ng.nodes.new('NodeGroupOutput')
    pb = ng.nodes.new('ShaderNodeBsdfPrincipled')
    ng.links.new(gi.outputs['Base Color'], pb.inputs['Base Color'])
    ng.links.new(gi.outputs['Metallic'], pb.inputs['Metallic'])
    ng.links.new(gi.outputs['Roughness'], pb.inputs['Roughness'])
    ng.links.new(pb.outputs['BSDF'], go.inputs['BSDF'])
    return ng


def ng_checker():
    ng = bpy.data.node_groups.new("NG_Checker", "ShaderNodeTree")
    it = ng.interface
    s = it.new_socket("Color A", in_out='INPUT', socket_type='NodeSocketColor')
    s.default_value = (1, 1, 1, 1)
    s = it.new_socket("Color B", in_out='INPUT', socket_type='NodeSocketColor')
    s.default_value = (0, 0, 0, 1)
    s = it.new_socket("Scale", in_out='INPUT', socket_type='NodeSocketFloat')
    s.default_value = 8.0
    it.new_socket("Color", in_out='OUTPUT', socket_type='NodeSocketColor')
    gi = ng.nodes.new('NodeGroupInput')
    go = ng.nodes.new('NodeGroupOutput')
    tc = ng.nodes.new('ShaderNodeTexCoord')
    ck = ng.nodes.new('ShaderNodeTexChecker')
    ng.links.new(tc.outputs['Object'], ck.inputs['Vector'])
    ng.links.new(gi.outputs['Color A'], ck.inputs['Color1'])
    ng.links.new(gi.outputs['Color B'], ck.inputs['Color2'])
    ng.links.new(gi.outputs['Scale'], ck.inputs['Scale'])
    ng.links.new(ck.outputs['Color'], go.inputs['Color'])
    return ng


def mat_group_painted(name, ng, rgb, metal=0.0, rough=0.5):
    m = mat_new(name)
    nt = m.node_tree
    nt.nodes.clear()
    g = nt.nodes.new('ShaderNodeGroup')
    g.node_tree = ng
    g.inputs['Base Color'].default_value = rgba(rgb)
    g.inputs['Metallic'].default_value = metal
    g.inputs['Roughness'].default_value = rough
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(g.outputs['BSDF'], out.inputs['Surface'])
    return m


def mat_group_checker(name, ng, ca, cb, scale, rough=0.5):
    m = mat_new(name)
    nt = m.node_tree
    b = PBSDF(m)
    g = nt.nodes.new('ShaderNodeGroup')
    g.node_tree = ng
    g.inputs['Color A'].default_value = rgba(ca)
    g.inputs['Color B'].default_value = rgba(cb)
    g.inputs['Scale'].default_value = scale
    nt.links.new(g.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = rough
    return m


# ----------------------------------------------------------------------------
# ジオメトリノード
# ----------------------------------------------------------------------------
def gn_group(name):
    ng = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    if hasattr(ng, "is_modifier"):
        ng.is_modifier = True
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    return ng


def gn_rv(ng, dtype, mn, mx):
    """Random Value。4.2 は型ごとに別ソケット、5.x は1本なので enabled で拾う"""
    n = ng.nodes.new('FunctionNodeRandomValue')
    n.data_type = dtype
    mins = [s for s in n.inputs if s.name == 'Min' and s.enabled]
    maxs = [s for s in n.inputs if s.name == 'Max' and s.enabled]
    mins[0].default_value = mn
    maxs[0].default_value = mx
    outs = [s for s in n.outputs if s.enabled]
    return n, outs[0]


def gn_euler_to_rot(ng, vec_socket):
    """Euler(vector) → Rotation 型。無ければそのままリンク"""
    try:
        n = ng.nodes.new('FunctionNodeEulerToRotation')
        ng.links.new(vec_socket, n.inputs['Euler'])
        return n.outputs['Rotation']
    except Exception:
        return vec_socket


def set_gn_input(mod, ident, value):
    """GN モディファイアの入力値。5.x は mod.properties.inputs[...]、4.2 は mod[...]"""
    if hasattr(mod, "properties"):
        mod.properties.inputs[ident] = value
    else:
        mod[ident] = value


def build_gn_crowd(variants_coll):
    ng = gn_group("GN_CrowdSticks")
    sd = ng.interface.new_socket('Density', in_out='INPUT', socket_type='NodeSocketFloat')
    sd.default_value = 0.9
    ss = ng.interface.new_socket('Seed', in_out='INPUT', socket_type='NodeSocketInt')
    ss.default_value = 3
    gi = ng.nodes.new('NodeGroupInput')
    go = ng.nodes.new('NodeGroupOutput')
    dist = ng.nodes.new('GeometryNodeDistributePointsOnFaces')
    dist.distribute_method = 'RANDOM'
    ci = ng.nodes.new('GeometryNodeCollectionInfo')
    ci.inputs['Collection'].default_value = variants_coll
    ci.inputs['Separate Children'].default_value = True
    ci.inputs['Reset Children'].default_value = True
    iop = ng.nodes.new('GeometryNodeInstanceOnPoints')
    iop.inputs['Pick Instance'].default_value = True
    rot_n, rot_out = gn_rv(ng, 'FLOAT_VECTOR', (-0.12, -0.12, 0.0), (0.12, 0.12, 6.2832))
    sc_n, sc_out = gn_rv(ng, 'FLOAT', 0.75, 1.30)
    idx_n, idx_out = gn_rv(ng, 'INT', 0, 1)
    join = ng.nodes.new('GeometryNodeJoinGeometry')
    L = ng.links.new
    L(gi.outputs['Geometry'], dist.inputs['Mesh'])
    L(gi.outputs['Density'], dist.inputs['Density'])
    L(gi.outputs['Seed'], dist.inputs['Seed'])
    L(dist.outputs['Points'], iop.inputs['Points'])
    L(ci.outputs['Instances'], iop.inputs['Instance'])
    L(idx_out, iop.inputs['Instance Index'])
    L(gn_euler_to_rot(ng, rot_out), iop.inputs['Rotation'])
    L(sc_out, iop.inputs['Scale'])
    L(gi.outputs['Geometry'], join.inputs['Geometry'])
    L(iop.outputs['Instances'], join.inputs['Geometry'])
    L(join.outputs['Geometry'], go.inputs['Geometry'])
    return ng, sd.identifier, ss.identifier


def build_gn_foam(spike_obj):
    ng = gn_group("GN_ScatterFoam")
    sd = ng.interface.new_socket('Density', in_out='INPUT', socket_type='NodeSocketFloat')
    sd.default_value = 6.0
    ss = ng.interface.new_socket('Seed', in_out='INPUT', socket_type='NodeSocketInt')
    ss.default_value = 1
    gi = ng.nodes.new('NodeGroupInput')
    go = ng.nodes.new('NodeGroupOutput')
    dist = ng.nodes.new('GeometryNodeDistributePointsOnFaces')
    dist.distribute_method = 'POISSON'
    dist.inputs['Distance Min'].default_value = 0.30
    oi = ng.nodes.new('GeometryNodeObjectInfo')
    oi.inputs['Object'].default_value = spike_obj
    oi.inputs['As Instance'].default_value = True
    iop = ng.nodes.new('GeometryNodeInstanceOnPoints')
    rin = ng.nodes.new('GeometryNodeRotateInstances')
    sin = ng.nodes.new('GeometryNodeScaleInstances')
    rz_n, rz_out = gn_rv(ng, 'FLOAT_VECTOR', (0.0, 0.0, 0.0), (0.0, 0.0, 6.2832))
    rs_n, rs_out = gn_rv(ng, 'FLOAT', 0.6, 1.5)
    join = ng.nodes.new('GeometryNodeJoinGeometry')
    L = ng.links.new
    L(gi.outputs['Geometry'], dist.inputs['Mesh'])
    L(gi.outputs['Density'], dist.inputs['Density Max'])
    L(gi.outputs['Seed'], dist.inputs['Seed'])
    L(dist.outputs['Points'], iop.inputs['Points'])
    L(dist.outputs['Rotation'], iop.inputs['Rotation'])
    L(oi.outputs['Geometry'], iop.inputs['Instance'])
    L(iop.outputs['Instances'], rin.inputs['Instances'])
    L(gn_euler_to_rot(ng, rz_out), rin.inputs['Rotation'])
    rin.inputs['Local Space'].default_value = True
    L(rin.outputs['Instances'], sin.inputs['Instances'])
    L(rs_out, sin.inputs['Scale'])
    L(gi.outputs['Geometry'], join.inputs['Geometry'])
    L(sin.outputs['Instances'], join.inputs['Geometry'])
    L(join.outputs['Geometry'], go.inputs['Geometry'])
    return ng, sd.identifier, ss.identifier


# ----------------------------------------------------------------------------
# ライト・カメラ
# ----------------------------------------------------------------------------
def add_light(name, kind, loc, coll, energy=1000.0, color=(1, 1, 1), target=None,
              spot_deg=None, size=None, parent=None, local=False, shadow=True):
    ld = bpy.data.lights.new(name, kind)
    ld.energy = energy
    ld.color = color
    if kind == 'SPOT' and spot_deg:
        ld.spot_size = math.radians(spot_deg)
        ld.spot_blend = 0.4
    if kind == 'AREA' and size:
        ld.size = size
    if hasattr(ld, "use_shadow"):
        ld.use_shadow = shadow
    obj = bpy.data.objects.new(name, ld)
    coll.objects.link(obj)
    obj.location = loc
    if target is not None and not local:
        obj.rotation_euler = aim_euler(loc, target)
    if parent is not None:
        parent_plain(obj, parent)
    return obj


# ----------------------------------------------------------------------------
# フロアモニターのリンク元（別 .blend）
# ----------------------------------------------------------------------------
def build_wedge_lib():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    coll = bpy.data.collections.new("WedgeMonitor")
    m_body = mat_color("M_Wedge_Black", (0.025, 0.025, 0.03), 0.45)
    m_grille = mat_color("M_Wedge_Grille", (0.20, 0.20, 0.23), 0.4, 0.9)
    verts = []
    for x in (-0.4, 0.4):
        verts += [(x, -0.3, 0.0), (x, 0.3, 0.0), (x, 0.3, 0.45), (x, -0.3, 0.12)]
    faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (3, 2, 6, 7), (1, 5, 6, 2), (0, 3, 7, 4)]
    me = bpy.data.meshes.new("Wedge_Body")
    me.from_pydata(verts, [], faces)
    me.update()
    bmx = bmesh.new()
    bmx.from_mesh(me)
    bmesh.ops.recalc_face_normals(bmx, faces=bmx.faces[:])
    bmx.to_mesh(me)
    bmx.free()
    me.materials.append(m_body)
    o1 = bpy.data.objects.new("Wedge_Body", me)
    coll.objects.link(o1)
    bm = bm_new()
    theta = math.atan(0.33 / 0.6)
    bm_box(bm, (0.7, 0.5, 0.012), center=(0, 0.0, 0.2905), rot=(theta, 0, 0))
    o2 = finish_mesh("Wedge_Grille", bm, coll, m_grille, smooth=False)
    bpy.data.libraries.write(LIB_PATH, {coll}, fake_user=True)


# ----------------------------------------------------------------------------
# 本体
# ----------------------------------------------------------------------------
def build_stage():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = "Live"
    vl = bpy.context.view_layer

    # ---------- 画像 ----------
    IMG = {
        "led_main": tex_led_main(),
        "led_side": tex_led_side(),
        "floor_tile": tex_floor_tile(),
        "deck_planks": tex_deck_planks(),
        "grille": tex_grille(),
        "banner_alpha": tex_banner_alpha(),
    }

    # ---------- コレクション ----------
    c_stage = new_coll("Stage")
    c_struct = new_coll("Structure", c_stage)
    c_screens = new_coll("Screens", c_stage)
    c_truss = new_coll("Truss", c_stage)
    c_aud = new_coll("Audience", c_stage)
    c_light = new_coll("Lighting", c_stage)
    c_props = new_coll("Props", c_stage)
    c_audio = new_coll("Audio", c_stage)
    c_fx = new_coll("FX", c_stage)
    c_help = new_coll("Helpers")                 # コレクションごとレンダー無効
    c_src = new_coll("Sources")                  # 除外（ビューレイヤーから外す）
    c_gn_src = new_coll("GN_Sources", c_src)
    c_stick = new_coll("StickVariants", c_gn_src)
    c_driver = new_coll("Driver", c_src)
    c_cab = new_coll("SpeakerCab", c_src)
    c_stack = new_coll("SpeakerStack", c_src)
    c_wip = new_coll("WIP_Drafts")               # 除外（下書き置き場）

    # ---------- 共通のノードグループ・材質 ----------
    NGP = ng_painted_metal()
    NGC = ng_checker()

    M = {}
    M['floor_vc'] = mat_new("M_StageFloor_VC")
    nt = M['floor_vc'].node_tree
    vcn = nt.nodes.new('ShaderNodeVertexColor')
    vcn.layer_name = "Col"
    nt.links.new(vcn.outputs['Color'], PBSDF(M['floor_vc']).inputs['Base Color'])
    PBSDF(M['floor_vc']).inputs['Roughness'].default_value = 0.18
    M['runway'] = mat_image("M_Runway_Tile", IMG["floor_tile"], 0.25, uvmap="UV_Tile")
    M['deck'] = mat_image("M_Deck_Planks", IMG["deck_planks"], 0.7)
    # コンクリートのプロシージャル（ノイズ→ランプ→Base Color、Bump つき）
    CONC_A, CONC_B = (0.08, 0.08, 0.09), (0.17, 0.17, 0.19)
    M['conc'] = mat_proc_metal("M_Concrete_Proc", CONC_A, CONC_B, 6.0, metal=0.0, rough=0.55)
    WALL = (0.03, 0.03, 0.04)
    M['wall'] = mat_group_painted("M_Wall_Trim", NGP, WALL, 0.1, 0.6)
    FOAM = (0.045, 0.045, 0.05)
    M['foam'] = mat_group_painted("M_Foam_Charcoal", NGP, FOAM, 0.0, 0.95)
    CURT = (0.35, 0.02, 0.04)
    M['curtain'] = mat_color("M_Curtain_Velvet", CURT, 0.95)
    CEIL = (0.02, 0.02, 0.025)
    M['ceiling'] = mat_color("M_Ceiling_Dark", CEIL, 0.8)
    M['led_main'] = mat_image_emission_shader("M_LED_Main", IMG["led_main"], 3.0)
    FRAME = (0.08, 0.08, 0.09)
    M['led_frame'] = mat_group_painted("M_LED_Frame", NGP, FRAME, 0.8, 0.4)
    M['led_side'] = mat_image_principled_emissive("M_LED_Side", IMG["led_side"], 1.5)
    LEDR = (1.0, 0.08, 0.45)
    M['led_solid'] = mat_emission("M_LED_Solid_Pink", LEDR, 5.0)
    strip_cols = [(0.0, 0.9, 1.0), (1.0, 0.1, 0.5), (1.0, 0.7, 0.05), (0.3, 1.0, 0.2)]
    M['strip'] = [mat_emission("M_LED_Strip_%d" % i, c, 6.0) for i, c in enumerate(strip_cols)]
    neon_cols = [(1.0, 0.2, 0.6), (0.1, 0.8, 1.0)]
    M['neon'] = [mat_emission("M_Neon_%d" % i, c, 8.0) for i, c in enumerate(neon_cols)]
    TR_A, TR_B = (0.28, 0.29, 0.30), (0.70, 0.72, 0.75)
    M['truss'] = mat_proc_metal("M_Truss_Metal", TR_A, TR_B, 60.0, metal=1.0, rough=0.35)
    CAB_CONE = (0.15, 0.15, 0.17)
    M['cone'] = mat_color("M_Driver_Cone", CAB_CONE, 0.6)
    CAB_CAP = (0.75, 0.76, 0.78)
    M['cap'] = mat_color("M_Driver_Cap", CAB_CAP, 0.25, 1.0)
    M['cab'] = mat_image("M_Cab_Grille", IMG["grille"], 0.5)
    PAR = (0.02, 0.02, 0.022)
    M['par'] = mat_color("M_Par_Housing", PAR, 0.4, 0.6)
    beam_cols = [(0.2, 0.9, 1.0), (1.0, 0.2, 0.7), (1.0, 0.75, 0.2)]
    M['beam'] = [mat_translucent("M_Beam_%d" % i, c, 0.15, emission=2.0) for i, c in enumerate(beam_cols)]
    MIR = (0.9, 0.9, 0.95)
    M['mirror'] = mat_color("M_ミラー金属", MIR, 0.03, 1.0)
    ROPE = (0.02, 0.02, 0.02)
    M['rope'] = mat_color("M_Rope_Black", ROPE, 0.9)
    DJB = (0.04, 0.04, 0.06)
    M['dj'] = mat_color("M_DJ_Booth", DJB, 0.15)
    DJT = (0.55, 0.56, 0.6)
    M['djt'] = mat_color("M_DJ_Table_Alu", DJT, 0.3, 1.0)
    MIC = (0.03, 0.03, 0.03)
    M['mic'] = mat_color("M_Mic_Black", MIC, 0.5, 0.3)
    HZ_A, HZ_B = (0.9, 0.7, 0.02), (0.02, 0.02, 0.02)
    M['hazard'] = mat_group_checker("M_Hazard_Checker", NGC, HZ_A, HZ_B, 6.0, 0.6)
    RAIL = (0.6, 0.6, 0.65)
    M['rail'] = mat_color("M_Rail_Steel", RAIL, 0.3, 1.0)
    CABLE = (0.01, 0.01, 0.01)
    M['cable'] = mat_color("M_Cable_Black", CABLE, 0.8)
    GLASS = (0.75, 0.92, 1.0)
    M['glass'] = mat_glass("M_Glass_Clear", GLASS)
    SIGN = (1.0, 0.45, 0.05)
    M['sign'] = mat_emission("M_Sign_Neon", SIGN, 10.0)
    M['banner'] = mat_alpha_image("M_Banner_Logo", IMG["banner_alpha"])
    M['fog'] = mat_volume_only("M_Fog_Volume", 0.012)
    CONF = (1.0, 0.25, 0.6)
    M['confetti'] = mat_color("M_Confetti_Pink", CONF, 0.5)
    CY = (0.0, 0.9, 1.0)
    MG = (1.0, 0.1, 0.8)
    M['stick_a'] = mat_emission("M_Glow_Cyan", CY, 7.0)
    M['stick_b'] = mat_emission("M_Glow_Magenta", MG, 7.0)
    DRAFT = (0.5, 0.5, 0.5)
    M['draft'] = mat_color("M_Draft_Gray", DRAFT, 0.8)

    # =========================================================
    # 構造
    # =========================================================
    # --- ステージ床: 頂点カラーで塗った格子（UV 2 枚）
    def floor_z(X, Y):
        return np.zeros_like(X)

    me, verts = grid_mesh("Stage_Floor", 24.0, 14.0, 192, 112, uv_names=("UVMap", "UV_Lightmap"))
    X, Y = verts[:, 0], verts[:, 1]
    r = np.hypot(X, Y - 0.5)
    base = np.array([0.020, 0.025, 0.070], np.float32)
    col = np.tile(base, (len(X), 1))
    for rad, c in ((3.0, (0.9, 0.1, 0.5)), (6.0, (0.1, 0.7, 0.9)), (9.0, (0.9, 0.1, 0.5))):
        col[np.abs(r - rad) < 0.18] = c
    col[np.abs(X) < 0.10] = (0.1, 0.7, 0.9)
    col[np.abs(Y - 0.5) < 0.10] = (1.0, 0.8, 0.1)
    col[(np.abs(X) > 11.55) | (np.abs(Y) > 6.55)] = (0.9, 0.9, 0.95)
    ca = me.color_attributes.new("Col", 'FLOAT_COLOR', 'POINT')
    rgba_arr = np.concatenate([col, np.ones((len(X), 1), np.float32)], axis=1)
    ca.data.foreach_set("color", rgba_arr.ravel())
    STATE['floor_dom'] = [float(x) for x in base]
    me.materials.append(M['floor_vc'])
    o_floor = bpy.data.objects.new("Stage_Floor", me)
    c_struct.objects.link(o_floor)
    o_floor.location = (0, 0, 1.0)
    me.shade_smooth()
    reg(o_floor, "格子状の平面に頂点カラー（同心円・十字・外周の白枠）を塗り、Color Attribute ノードで Base Color に繋いだ床。UV は2枚（UVMap と UV_Lightmap、後者は未使用）",
        True, "画面に見える床。頂点カラーが色の情報",
        A_proc(STATE['floor_dom']), material="M_StageFloor_VC", uv_layers=["UVMap", "UV_Lightmap"],
        color_attribute="Col")

    # --- ランウェイ（UV 2枚・2枚目を使う）
    bm = bm_new()
    uv2 = bm.loops.layers.uv.new("UV_Tile")
    bm_box(bm, (4.0, 9.0, 1.0), center=(0, 0, 0))
    for f in bm.faces:
        for lp in f.loops:
            co = lp.vert.co
            lp[uv2].uv = ((co.x + 2.0) / 4.0 * 4.0, (co.y + 4.5) / 9.0 * 9.0)   # 1m=1タイル
    o_run = finish_mesh("Stage_Runway", bm, c_struct, M['runway'], loc=(0, -11.5, 0.5), smooth=False)
    reg(o_run, "箱型メッシュ。UV が2枚あり、画像テクスチャは UV Map ノードで【2枚目 UV_Tile】を指定して繰り返し貼る。1枚目 UVMap は箱展開のまま（アクティブ UV と実際に使う UV が違う）",
        True, "画面に見える張り出し舞台", A_image("floor_tile.png"), material="M_Runway_Tile",
        uv_layers=["UVMap", "UV_Tile"], uv_used="UV_Tile")

    # --- ステップ（5段）
    for i in range(5):
        hgt = 0.9 - 0.2 * i
        bm = bm_new()
        bm_box(bm, (3.0, 0.5, hgt), center=(0, 0, 0))
        o = finish_mesh("Stage_Step_%02d" % (i + 1), bm, c_struct, M['deck'],
                        loc=(7.5, -7.25 - 0.5 * i, hgt / 2), smooth=False)
        reg(o, "箱メッシュ（段ごとに別オブジェクト）＋ 木目の画像", True, "画面に見える階段", A_image("deck_planks.png"),
            material="M_Deck_Planks")

    # --- 客席の床 + 散布（ジオメトリノード: Distribute Points on Faces → Instance on Points）
    bm = bm_new()
    bm_cyl(bm, 0.02, 0.02, 0.5, segs=6, center=(0, 0, 1.8), rot=None)
    stick_a = finish_mesh("Stick_A", bm, c_stick, M['stick_a'], smooth=False)
    bm = bm_new()
    bm_cyl(bm, 0.03, 0.03, 0.4, segs=6, center=(0, 0, 1.7), rot=None)
    stick_b = finish_mesh("Stick_B", bm, c_stick, M['stick_b'], smooth=False)
    reg(stick_a, "GN 散布の元（コレクション StickVariants の1つ目）。6角柱の光る棒。Sources 配下で除外してある",
        False, "散布の元ネタ。除外コレクションの中にあり、ステージには並べられた複製だけが出る", A_emit(CY),
        material="M_Glow_Cyan", is_instance_source=True)
    reg(stick_b, "GN 散布の元（StickVariants の2つ目）。太めのマゼンタの棒",
        False, "散布の元ネタ（除外コレクション内）", A_emit(MG), material="M_Glow_Magenta",
        is_instance_source=True)

    me, verts = grid_mesh("Audience_Floor", 30.0, 17.0, 60, 34)
    me.materials.append(M['conc'])
    o_aud = bpy.data.objects.new("Audience_Floor", me)
    c_aud.objects.link(o_aud)
    o_aud.location = (0, -16.5, 0.0)
    ng_crowd, crowd_dens_id, crowd_seed_id = build_gn_crowd(c_stick)
    mod = o_aud.modifiers.new("GN_CrowdSticks", 'NODES')
    mod.node_group = ng_crowd
    set_gn_input(mod, crowd_dens_id, 0.9)
    set_gn_input(mod, crowd_seed_id, 7)
    reg(o_aud, "格子の床に Geometry Nodes（Distribute Points on Faces → Collection Info(Separate Children)+Pick Instance で2種から選ぶ Instance on Points、ランダム回転・拡大、元の床と Join）。床の材質はノイズ→カラーランプのプロシージャル",
        True, "客席の床（見える）と、その上に散布された光る棒（インスタンス）の持ち主。並べた元の2種は別行で should_export=false",
        A_proc(mean_rgb(CONC_A, CONC_B)), material="M_Concrete_Proc", instance_kind="geometry_nodes",
        instance_sources=["Stick_A", "Stick_B"], instance_materials=["M_Glow_Cyan", "M_Glow_Magenta"],
        instance_appearance=[A_emit(CY), A_emit(MG)])

    # --- 背面の壁（UV 2枚・材質はノードグループ）
    bm = bm_new()
    bm.loops.layers.uv.new("UV_Lightmap")
    bm_box(bm, (26.0, 0.3, 12.0), center=(0, 0, 0))
    o_wall = finish_mesh("Hall_Wall_Back", bm, c_struct, M['wall'], loc=(0, 7.65, 6.0), smooth=False)
    reg(o_wall, "箱メッシュ。UV は2枚あるが材質は画像を使わない。材質は自作ノードグループ（NG_PaintedMetal: Base Color/Metallic/Roughness を入力に持つ Principled 入りグループ）にだけ繋がっている",
        True, "背面の壁（見える）", A_color(WALL), material="M_Wall_Trim", uv_layers=["UVMap", "UV_Lightmap"])

    # --- 側壁の吸音フォーム（ジオメトリノード: Poisson 散布 + Rotate/Scale Instances）
    bm = bm_new()
    bm_cyl(bm, 0.14, 0.01, 0.30, segs=4, center=(0, 0, 0.15), rot=None)    # 四角錐
    spike = finish_mesh("Spike_Src", bm, c_gn_src, M['foam'], smooth=False)
    reg(spike, "GN 散布の元（四角錐）。Sources 配下で除外", False, "散布の元ネタ（除外コレクション内）",
        A_color(FOAM), material="M_Foam_Charcoal", is_instance_source=True)
    ng_foam, foam_dens_id, foam_seed_id = build_gn_foam(spike)
    for side, sgn, seed in (("L", -1, 11), ("R", 1, 29)):
        me, verts = grid_mesh("Wall_Foam_" + side, 8.0, 15.5, 4, 8)
        me.materials.append(M['foam'])
        o = bpy.data.objects.new("Wall_Foam_" + side, me)
        c_struct.objects.link(o)
        o.location = (sgn * 13.0, -0.25, 5.0)
        o.rotation_euler = Euler((0, math.radians(90 if sgn < 0 else -90), 0))
        mod = o.modifiers.new("GN_ScatterFoam", 'NODES')
        mod.node_group = ng_foam
        set_gn_input(mod, foam_dens_id, 6.0)
        set_gn_input(mod, foam_seed_id, seed)
        reg(o, "側壁の平面に Geometry Nodes（Distribute Points on Faces[Poisson] → Instance on Points → Rotate Instances → Scale Instances → Join）で四角錐を敷き詰め。壁面自体は材質=ノードグループ",
            True, "側壁（見える）と、その上の吸音スパイク（インスタンス）の持ち主",
            A_color(FOAM), material="M_Foam_Charcoal", instance_kind="geometry_nodes",
            instance_sources=["Spike_Src"], instance_appearance=[A_color(FOAM)])

    # --- 天井パネル（Solidify モディファイア）
    bm = bm_new()
    bm_plane(bm, 30.0, 34.0)
    o_ceil = finish_mesh("Ceiling_Panel", bm, c_struct, M['ceiling'], loc=(0, -8.0, 12.0), smooth=False,
                         recalc=False)
    ms = o_ceil.modifiers.new("Solidify", 'SOLIDIFY')
    ms.thickness = 0.3
    reg(o_ceil, "1枚の平面 + Solidify モディファイア（厚み 0.3）。モディファイア込みで初めて立体になる",
        True, "天井。見える（カメラが見上げなくても形を持つ）", A_color(CEIL), material="M_Ceiling_Dark")

    # --- 背面のカーテン（頂点を波打たせた格子メッシュ）
    for side, sgn in (("L", -1), ("R", 1)):
        def curtain_z(X, Y, s=sgn):
            return 0.18 * np.sin(X * 5.0 + 0.7 * s) * (0.5 + 0.5 * (Y + 5.0) / 10.0)
        me, verts = grid_mesh("Curtain_" + side, 4.5, 10.0, 30, 60, zfunc=curtain_z)
        me.materials.append(M['curtain'])
        me.shade_smooth()
        o = bpy.data.objects.new("Curtain_" + side, me)
        c_struct.objects.link(o)
        o.location = (sgn * 10.75, 7.3, 6.6)
        o.rotation_euler = Euler((math.radians(90), 0, 0))
        reg(o, "平面格子の頂点を sin 波で押し出したカーテン（モディファイア無し）", True, "背面のカーテン",
            A_color(CURT), material="M_Curtain_Velvet")

    # =========================================================
    # スクリーン
    # =========================================================
    scr_root = bpy.data.objects.new("Screen_Group", None)
    c_screens.objects.link(scr_root)
    scr_root.empty_display_type = 'PLAIN_AXES'
    scr_root.location = (0, 7.0, 0.0)
    reg(scr_root, "スクリーン一式をまとめる親の空オブジェクト（形なし）", False, "Empty（形を持たない親）", A_none(),
        is_parent_only=True)

    bm = bm_new()
    bm_plane(bm, 16.0, 8.0)
    o_led = finish_mesh("LED_Main", bm, c_screens, M['led_main'], loc=(0, 0.2, 6.2),
                        rot=(math.radians(90), 0, 0), smooth=False, recalc=False)
    parent_plain(o_led, scr_root)
    o_led.location = (0, 0.2, 6.2)
    reg(o_led, "平面1枚。画像テクスチャ → Emission シェーダ（Principled を使わない）。LED スクリーンの定番", True,
        "メインの LED スクリーン（発光する画像）", A_image("led_main.png"), material="M_LED_Main")

    bm = bm_new()
    bm_box(bm, (16.8, 0.2, 8.8), center=(0, 0, 0))
    o = finish_mesh("LED_Main_Frame", bm, c_screens, M['led_frame'], loc=(0, 0.35, 6.2), smooth=False)
    parent_plain(o, scr_root)
    reg(o, "LED の額縁。箱メッシュ + ノードグループ材質", True, "画面に見える枠", A_color(FRAME), material="M_LED_Frame")

    for side, sgn in (("L", -1), ("R", 1)):
        bm = bm_new()
        bm_plane(bm, 2.4, 7.0)
        mat = M['led_side'] if side == "L" else M['led_solid']
        o = finish_mesh("LED_Side_" + side, bm, c_screens, mat, loc=(sgn * 10.6, 0.1, 5.0),
                        rot=(math.radians(90), 0, 0), smooth=False, recalc=False)
        parent_plain(o, scr_root)
        if side == "L":
            reg(o, "平面。Principled の Base Color と Emission Color の両方に同じ画像を繋ぐ（発光強度 1.5）",
                True, "サイドの LED（画像）", A_image("led_side.png"), material="M_LED_Side")
        else:
            reg(o, "平面。単色の Emission シェーダ（画像なし）", True, "サイドの LED（単色発光）", A_emit(LEDR),
                material="M_LED_Solid_Pink")

    for i in range(12):
        bm = bm_new()
        bm_box(bm, (1.2, 0.08, 0.08), center=(0, 0, 0))
        mi = i % 4
        o = finish_mesh("LED_Strip_%02d" % (i + 1), bm, c_screens, M['strip'][mi],
                        loc=(-9.9 + i * 1.8, 6.2, 1.3 + 0.0), smooth=False)
        reg(o, "細長い箱 + 単色 Emission シェーダ（4色を使い回し）", True, "床際の LED バー", A_emit(strip_cols[mi]),
            material="M_LED_Strip_%d" % mi)

    # --- ネオン管（ベベル付きカーブ）
    for i in range(6):
        cu = bpy.data.curves.new("Neon_%02d" % (i + 1), 'CURVE')
        cu.dimensions = '3D'
        cu.bevel_depth = 0.035
        cu.bevel_resolution = 2
        sp = cu.splines.new('POLY')
        if i < 3:    # 円形
            n = 48
            rad = 0.9 + 0.5 * i
            sp.points.add(n - 1)
            for k in range(n):
                a = 2 * math.pi * k / n
                sp.points[k].co = (rad * math.cos(a), 0, rad * math.sin(a), 1)
            sp.use_cyclic_u = True
            loc = (-10.6 if i % 2 == 0 else 10.6, 6.6, 8.5)
            tech = "ベベル付き POLY カーブ（円・閉じている）。発光材質"
        else:         # ジグザグ
            n = 17
            sp.points.add(n - 1)
            for k in range(n):
                sp.points[k].co = (-2.0 + 0.25 * k, 0, 0.35 * (1 if k % 2 else -1), 1)
            loc = (-5.0 + 5.0 * (i - 3), 6.6, 11.0)
            tech = "ベベル付き POLY カーブ（ジグザグ・開いている）。発光材質"
        cu.materials.append(M['neon'][i % 2])
        o = bpy.data.objects.new("Neon_%02d" % (i + 1), cu)
        c_screens.objects.link(o)
        o.location = loc
        reg(o, tech, True, "ネオン管。カーブだが bevel で厚みがあるので画面に見える形", A_emit(neon_cols[i % 2]),
            material="M_Neon_%d" % (i % 2))

    # =========================================================
    # トラス（配列 + カーブモディファイア）
    # =========================================================
    truss_root = bpy.data.objects.new("Truss_Group", None)
    c_truss.objects.link(truss_root)
    truss_root.empty_display_type = 'CUBE'
    truss_root.empty_display_size = 0.5
    truss_root.location = (0, 1.0, 0.5)
    reg(truss_root, "トラス一式をまとめる親の空オブジェクト（位置 (0,1,0.5)。子はこの分だけずれて配置される）", False,
        "Empty（形を持たない親）", A_none(), is_parent_only=True)
    PROOT = Vector(truss_root.location)

    def truss_seg(axis):
        bm = bm_new()
        c4 = [(-0.25, -0.25), (0.25, -0.25), (0.25, 0.25), (-0.25, 0.25)]
        for (cy, cz) in c4:
            bm_tube(bm, (0, cy, cz), (1.0, cy, cz), 0.025, sides=6, rings=4)
        for i in range(4):
            a, b = c4[i], c4[(i + 1) % 4]
            bm_tube(bm, (0, a[0], a[1]), (1.0, b[0], b[1]), 0.015, sides=5, rings=1)
        if axis == 'Z':
            bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(-math.pi / 2, 3, 'Y'), verts=bm.verts[:])
        return bm

    for name, y in (("Front", -4.0), ("Mid", 0.0), ("Back", 4.0)):
        cu = bpy.data.curves.new("Truss_Path_" + name, 'CURVE')
        cu.dimensions = '3D'
        cu.resolution_u = 24
        sp = cu.splines.new('BEZIER')
        sp.bezier_points.add(1)
        p0, p1 = sp.bezier_points[0], sp.bezier_points[1]
        p0.co = (0, 0, 0)
        p1.co = (22, 0, 0)
        p0.handle_left_type = p0.handle_right_type = 'FREE'
        p1.handle_left_type = p1.handle_right_type = 'FREE'
        p0.handle_left = (-3, 0, -1)
        p0.handle_right = (22 / 3, 0, 10 / 3)
        p1.handle_left = (22 * 2 / 3, 0, 10 / 3)
        p1.handle_right = (25, 0, -1)
        world_loc = Vector((-11.0, y, 8.0))
        oc = bpy.data.objects.new("Truss_Path_" + name, cu)
        c_truss.objects.link(oc)
        oc.location = world_loc - PROOT
        parent_plain(oc, truss_root)
        reg(oc, "トラスを曲げるためのガイドカーブ（ベベルも押し出しも無し＝レンダーに何も出ない）。Curve モディファイアの参照先として置いただけ",
            False, "ガイドカーブ。面を持たずレンダーされない", A_none(), is_guide_curve=True)

        bm = truss_seg('X')
        ot = finish_mesh("Truss_Arc_" + name, bm, c_truss, M['truss'], smooth=True)
        ot.location = world_loc - PROOT
        parent_plain(ot, truss_root)
        ma = ot.modifiers.new("Array", 'ARRAY')
        ma.fit_type = 'FIT_CURVE'
        ma.curve = oc
        ma.use_relative_offset = True
        ma.relative_offset_displace = (1.0, 0.0, 0.0)
        mc = ot.modifiers.new("Curve", 'CURVE')
        mc.object = oc
        mc.deform_axis = 'POS_X'
        reg(ot, "1スパン分（長さ1m・約160頂点）のトラスを Array(Fit Curve) で並べ、Curve モディファイアでアーチに沿わせる。元メッシュは1スパンだけでモディファイア込みで初めてトラス全体になる",
            True, "アーチ状のトラス（見える）", A_proc(mean_rgb(TR_A, TR_B)), material="M_Truss_Metal",
            modifiers=["ARRAY", "CURVE"])

    for k, (sgn, y) in enumerate(((-1, -4.0), (1, -4.0), (-1, 0.0), (1, 0.0), (-1, 4.0), (1, 4.0))):
        bm = truss_seg('Z')
        ot = finish_mesh("Truss_Tower_%d" % (k + 1), bm, c_truss, M['truss'], smooth=True)
        ot.location = Vector((sgn * 11.0, y, 1.0)) - PROOT
        parent_plain(ot, truss_root)
        ma = ot.modifiers.new("Array", 'ARRAY')
        ma.fit_type = 'FIXED_COUNT'
        ma.count = 7
        ma.relative_offset_displace = (0.0, 0.0, 1.0)
        reg(ot, "縦向き1スパンの Array（7個）の単純なトラスタワー", True, "アーチを支える柱（見える）",
            A_proc(mean_rgb(TR_A, TR_B)), material="M_Truss_Metal", modifiers=["ARRAY"])

    # =========================================================
    # スピーカー（コレクションインスタンスの入れ子: Stack → Cab → Driver）
    # =========================================================
    bm = bm_new()
    bm_cyl(bm, 0.28, 0.28, 0.04, segs=24, center=(0, 0, 0.0))
    cone = finish_mesh("Driver_Cone", bm, c_driver, M['cone'], smooth=True)
    bm = bm_new()
    bm_uvsphere(bm, 0.10, 12, 6, center=(0, 0, 0.03), scale=(1, 1, 0.5))
    cap = finish_mesh("Driver_Cap", bm, c_driver, M['cap'], smooth=True)
    bm = bm_new()
    bm_box(bm, (1.0, 0.8, 1.0), center=(0, 0, 0.5))
    cab = finish_mesh("Cab_Body", bm, c_cab, M['cab'], smooth=False)
    reg(cone, "入れ子の一番内側（コレクション Driver）のコーン。除外コレクション内", False,
        "インスタンスの元（除外コレクション内）", A_color(CAB_CONE), material="M_Driver_Cone", is_instance_source=True)
    reg(cap, "コレクション Driver のダストキャップ", False, "インスタンスの元（除外コレクション内）", A_color(CAB_CAP),
        material="M_Driver_Cap", is_instance_source=True)
    reg(cab, "コレクション SpeakerCab のキャビネット箱（画像=グリルの模様）", False,
        "インスタンスの元（除外コレクション内）", A_image("grille.png"), material="M_Cab_Grille", is_instance_source=True)
    for nm, loc in (("Driver_Inst_A", (0, -0.4, 0.72)), ("Driver_Inst_B", (0, -0.4, 0.27))):
        e = bpy.data.objects.new(nm, None)
        c_cab.objects.link(e)
        e.instance_type = 'COLLECTION'
        e.instance_collection = c_driver
        e.location = loc
        e.rotation_euler = Euler((math.radians(90), 0, 0))
        e.empty_display_size = 0.2
        reg(e, "SpeakerCab 内で Driver コレクションをインスタンスする空オブジェクト（入れ子の2段目）", False,
            "インスタンスの元（除外コレクション内の部品）", A_none(), is_instance_source=True, nested_level=2)
    for k in range(3):
        e = bpy.data.objects.new("Cab_Inst_%d" % (k + 1), None)
        c_stack.objects.link(e)
        e.instance_type = 'COLLECTION'
        e.instance_collection = c_cab
        e.location = (0, 0, k * 1.0)
        e.empty_display_size = 0.3
        reg(e, "SpeakerStack 内で SpeakerCab をインスタンスする空オブジェクト（入れ子の1段目）", False,
            "インスタンスの元（除外コレクション内の部品）", A_none(), is_instance_source=True, nested_level=1)

    PA_LEAF = 3 * (1 + 2 * 2)
    pa_defs = [("PA_Stack_L", (-10.5, 3.0, 1.0), math.radians(12), 1.0, 1.0),
               ("PA_Stack_R", (10.5, 3.0, 1.0), math.radians(-12), 1.0, -1.0),
               ("FrontFill_L", (-5.5, -5.0, 1.0), math.radians(8), 0.6, 1.0),
               ("FrontFill_R", (5.5, -5.0, 1.0), math.radians(-8), 0.6, -1.0)]
    for nm, loc, rz, sc, mirror in pa_defs:
        e = bpy.data.objects.new(nm, None)
        c_audio.objects.link(e)
        e.instance_type = 'COLLECTION'
        e.instance_collection = c_stack
        e.location = loc
        e.rotation_euler = Euler((0, 0, rz))
        e.scale = (sc * mirror, sc, sc)
        e.empty_display_size = 0.5
        reg(e, "コレクション SpeakerStack を置いた空オブジェクト（Stack → Cab×3 → Driver×2 の3段入れ子）。" +
            ("X スケールがマイナス（ミラー配置）" if mirror < 0 else "通常配置") + "、縮尺 %.1f" % sc,
            True, "スピーカースタック。入れ子の末端にメッシュが15個入っている", A_none(),
            material=None, instances=PA_LEAF, instance_kind="collection_instance_nested",
            instance_note="Cab_Body(1)+Driver_Cone(2)+Driver_Cap(2) を Cab ごとに ×3段 = 15 メッシュ",
            negative_scale=bool(mirror < 0))

    # --- リンク .blend のフロアモニター
    with bpy.data.libraries.load(LIB_PATH, link=True, relative=True) as (src, dst):
        dst.collections = ["WedgeMonitor"]
    wedge_coll = dst.collections[0]
    for k, (x, rz) in enumerate(((-4.0, 0.0), (0.0, 0.0), (4.0, 0.0))):
        e = bpy.data.objects.new("Wedge_Monitor_%d" % (k + 1), None)
        c_audio.objects.link(e)
        e.instance_type = 'COLLECTION'
        e.instance_collection = wedge_coll
        e.location = (x, -5.8, 1.0)
        e.rotation_euler = Euler((0, 0, math.radians(rz + (k - 1) * -10)))
        e.empty_display_size = 0.3
        reg(e, "別ファイル wedge_lib.blend からリンクしたコレクション WedgeMonitor（本体＋グリル板の2メッシュ）のインスタンス",
            True, "足元のフロアモニター（リンク元ライブラリの中身が実体）", A_none(), instances=2,
            instance_kind="linked_collection_instance", library="wedge_lib.blend",
            instance_note="Wedge_Body + Wedge_Grille の2メッシュ")

    # =========================================================
    # 照明器具・ライト・カメラ
    # =========================================================
    def truss_z(x):
        u = (x + 11.0) / 22.0
        return 8.0 + 10.0 * u * (1.0 - u)

    pars = []
    par_cols = [(0.2, 0.9, 1.0), (1.0, 0.2, 0.7), (1.0, 0.75, 0.2), (1.0, 1.0, 1.0)]
    xs = np.linspace(-9.0, 9.0, 8)
    n_par = 0
    for row, y in (("F", -4.0), ("B", 4.0)):
        for i, x in enumerate(xs):
            n_par += 1
            loc = (float(x), y, truss_z(float(x)) - 0.55)
            tgt = (float(x) * 0.45, -0.5 + (1.0 if row == "B" else -1.0) * 1.5, 1.0)
            bm = bm_new()
            bm_cyl(bm, 0.14, 0.11, 0.32, segs=32, center=(0, 0, 0))
            can = finish_mesh("Par_Can_%02d" % n_par, bm, c_light, M['par'], loc=loc, smooth=True)
            can.rotation_euler = aim_euler(loc, tgt)
            reg(can, "円柱メッシュのパーライト本体（Par_Spot とセット）", True, "吊り込んだ照明器具（見える）", A_color(PAR),
                material="M_Par_Housing")
            sp = add_light("Par_Spot_%02d" % n_par, 'SPOT', (0, 0, -0.17), c_light, energy=700.0,
                           color=par_cols[n_par % 4], spot_deg=28, parent=can, local=True)
            reg(sp, "パーカンの子にしたスポットライト", False, "ライト（形を持たない）", A_none(), is_light=True)
            pars.append((can, loc, tgt, n_par))

    for nm, loc in (("Area_Key_L", (-7.0, -9.0, 7.0)), ("Area_Key_R", (7.0, -9.0, 7.0))):
        a = add_light(nm, 'AREA', loc, c_light, energy=1500.0, color=(1.0, 0.92, 0.85), target=(0, 0, 2.0), size=4.0)
        reg(a, "エリアライト", False, "ライト", A_none(), is_light=True)
    for k in range(4):
        p = add_light("Fill_Point_%02d" % (k + 1), 'POINT', (-9.0 + 6.0 * k, -9.5, 3.0), c_light, energy=400.0,
                      color=par_cols[k], shadow=False)
        reg(p, "ポイントライト", False, "ライト", A_none(), is_light=True)

    cam_d = bpy.data.cameras.new("Cam_Main")
    cam_d.lens = 28
    cam_d.clip_end = 300.0
    cam = bpy.data.objects.new("Cam_Main", cam_d)
    c_light.objects.link(cam)
    cam.location = (0.0, -31.0, 3.6)
    cam.rotation_euler = aim_euler(cam.location, (0, 0, 5.0))
    scene.camera = cam
    reg(cam, "メインカメラ", False, "カメラ", A_none(), is_camera=True)
    cam2_d = bpy.data.cameras.new("Cam_Side")
    cam2_d.lens = 50
    cam2 = bpy.data.objects.new("Cam_Side", cam2_d)
    c_light.objects.link(cam2)
    cam2.location = (-16.0, -12.0, 2.5)
    cam2.rotation_euler = aim_euler(cam2.location, (0, 0, 4.0))
    reg(cam2, "サイドからのカメラ", False, "カメラ", A_none(), is_camera=True)

    # --- ビーム（半透明の円錐）
    sel = [p for p in pars if p[3] in (1, 3, 6, 8, 9, 11, 14, 16)]
    for j, (can, loc, tgt, n) in enumerate(sel):
        L = (Vector(tgt) - Vector(loc)).length
        bm = bm_new()
        bm_cyl(bm, L * 0.11, 0.02, L, segs=20, center=(0, 0, -L / 2), cap=False)
        o = finish_mesh("Beam_%02d" % (j + 1), bm, c_fx, M['beam'][j % 3], loc=(loc[0], loc[1], loc[2] - 0.2), smooth=True,
                        recalc=False)
        o.rotation_euler = aim_euler((loc[0], loc[1], loc[2] - 0.2), tgt)
        reg(o, "光の筋を表す半透明の円錐（アルファ 0.15・発光つき・フタ無し）。MMD の舞台でよく置く演出", True,
            "半透明ビーム（見える）", A_trans(0.15, beam_cols[j % 3]), material="M_Beam_%d" % (j % 3))

    # =========================================================
    # ミラーボール（高ポリゴン）
    # =========================================================
    bm = bm_new()
    bm_ico(bm, 0.9, 7, center=(0, 0, 0))
    ball = finish_mesh("ミラーボール", bm, c_props, M['mirror'], loc=(0, 0.0, 7.4), smooth=False)
    reg(ball, "アイコスフィア（細分化7＝約4万頂点）をフラットシェードにしたミラーボール。材質は金属・粗さ 0.03（日本語名のオブジェクト・材質）",
        True, "ミラーボール（見える・高ポリゴン）", A_color(MIR), material="M_ミラー金属")
    bm = bm_new()
    bm_tube(bm, (0, 0, 0), (0, 0, 2.0), 0.012, sides=6, rings=1)
    rope = finish_mesh("Ball_Rope", bm, c_props, M['rope'], loc=(0, 0.0, 8.3), smooth=False)
    reg(rope, "細い6角柱のロープ", True, "ミラーボールを吊るロープ（見える）", A_color(ROPE), material="M_Rope_Black")

    # =========================================================
    # DJ ブース（ビューポート/レンダーで細分化レベルが違う）
    # =========================================================
    bm = bm_new()
    bm_box(bm, (5.0, 1.6, 1.1), center=(0, 0, 0))
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=1, use_grid_fill=True)
    dj = finish_mesh("DJ_Booth", bm, c_props, M['dj'], loc=(0, 2.5, 1.55), smooth=True)
    mb = dj.modifiers.new("Bevel", 'BEVEL')
    mb.width = 0.08
    mb.segments = 2
    mss = dj.modifiers.new("Subsurf", 'SUBSURF')
    mss.levels = 1
    mss.render_levels = 3
    reg(dj, "分割した箱 + Bevel + Subdivision Surface（ビューポート=1、レンダー=3）。どちらの細分化レベルで出すかで頂点数が変わる",
        True, "DJ ブース（見える）", A_color(DJB), material="M_DJ_Booth", modifiers=["BEVEL", "SUBSURF"],
        subsurf_levels=1, subsurf_render_levels=3)
    bm = bm_new()
    bm_box(bm, (4.8, 1.3, 0.08), center=(0, 0, 0))
    djt = finish_mesh("DJ_Table", bm, c_props, M['djt'], loc=(0, 2.45, 2.14), smooth=False)
    reg(djt, "薄い箱（アルミ）", True, "DJ テーブル（見える）", A_color(DJT), material="M_DJ_Table_Alu")

    # --- 手前のガラス（Transmission）
    for k in range(6):
        ang = math.radians(-150 + k * 24)       # 弧状に並べる
        cx, cy = 0.0 + 3.8 * math.cos(ang), 2.5 + 3.8 * math.sin(ang)
        bm = bm_new()
        bm_box(bm, (1.5, 0.05, 1.8), center=(0, 0, 0))
        g = finish_mesh("Glass_Panel_%02d" % (k + 1), bm, c_props, M['glass'], loc=(cx, cy, 1.9), smooth=False)
        g.rotation_euler = Euler((0, 0, ang + math.pi / 2))
        reg(g, "薄い箱 + Principled(Transmission 1.0, 粗さ 0.03, IOR 1.45)。アルファではなく透過で透明にしている", True,
            "DJ を囲うガラス板（見える・透明）", A_trans(0.3, GLASS), material="M_Glass_Clear")

    # --- マイクスタンド
    for k, x in enumerate((-3.0, 0.0, 3.0)):
        bm = bm_new()
        bm_cyl(bm, 0.22, 0.22, 0.03, segs=20, center=(0, 0, 0.015))
        bm_cyl(bm, 0.012, 0.012, 1.5, segs=8, center=(0, 0, 0.78))
        bm_ico(bm, 0.05, 2, center=(0, 0, 1.58))
        o = finish_mesh("Mic_Stand_%02d" % (k + 1), bm, c_props, M['mic'], loc=(x, -4.2 + (0.8 if k == 1 else 0), 1.0), smooth=True)
        reg(o, "円盤+ポール+ヘッドを1メッシュにまとめたマイクスタンド", True, "マイクスタンド（見える）", A_color(MIC),
            material="M_Mic_Black")

    # --- ミラー・モディファイアのアンプ列
    bm = bm_new()
    for i in range(3):
        bm_box(bm, (1.1, 0.7, 0.9), center=(2.0 + i * 1.3, 0, 0.0))
    amp = finish_mesh("Amp_Row_Half", bm, c_audio, M['hazard'], loc=(0, 5.6, 1.45), smooth=False)
    mm = amp.modifiers.new("Mirror", 'MIRROR')
    mm.use_axis[0] = True
    mm.use_clip = False
    reg(amp, "原点の右側にアンプ3台だけ作り、Mirror モディファイア(X)で左側にも出す。材質は自作ノードグループ（Checker 入り、黄黒）",
        True, "アンプの列（左右6台に見える）", A_proc(mean_rgb(HZ_A, HZ_B)), material="M_Hazard_Checker",
        modifiers=["MIRROR"])

    # --- バリケード
    for k in range(10):
        bm = bm_new()
        bm_cyl(bm, 0.05, 0.05, 1.1, segs=12, center=(0, 0, 0.55))
        o = finish_mesh("Barrier_Post_%02d" % (k + 1), bm, c_aud, M['hazard'], loc=(-13.5 + k * 3.0, -8.9, 0.0), smooth=True)
        reg(o, "円柱メッシュ + ノードグループ（Checker）材質。黄黒のシマ", True, "バリケードの支柱（見える）",
            A_proc(mean_rgb(HZ_A, HZ_B)), material="M_Hazard_Checker")
    bm = bm_new()
    bm_box(bm, (27.0, 0.05, 0.05), center=(0, 0, 0))
    o = finish_mesh("Barrier_Rail", bm, c_aud, M['rail'], loc=(0, -8.9, 1.05), smooth=False)
    reg(o, "細長い箱のレール", True, "バリケードのレール（見える）", A_color(RAIL), material="M_Rail_Steel")

    # --- ケーブル（ベベル付きカーブ）
    for k in range(8):
        x0 = -8.0 + k * 2.3
        cu = bpy.data.curves.new("Cable_%02d" % (k + 1), 'CURVE')
        cu.dimensions = '3D'
        cu.bevel_depth = 0.02
        cu.bevel_resolution = 1
        sp = cu.splines.new('POLY')
        n = 20
        sp.points.add(n - 1)
        x1 = x0 + (1.5 if k % 2 else -1.5)
        for i in range(n):
            t = i / (n - 1)
            x = x0 + (x1 - x0) * t
            z = 9.2 - 3.2 * (1 - (2 * t - 1) ** 2) * 0.5 - 3.0 * t
            sp.points[i].co = (x, 4.0, z, 1)
        cu.materials.append(M['cable'])
        o = bpy.data.objects.new("Cable_%02d" % (k + 1), cu)
        c_props.objects.link(o)
        reg(o, "ベベル付き POLY カーブ（垂れ下がるケーブル）", True, "ケーブル（見える）", A_color(CABLE), material="M_Cable_Black")

    # --- 看板テキスト（FONT）
    tc = bpy.data.curves.new("看板テキスト", 'FONT')
    tc.body = "LIVE NIGHT"
    tc.size = 1.5
    tc.extrude = 0.08
    tc.bevel_depth = 0.01
    tc.align_x = 'CENTER'
    tc.materials.append(M['sign'])
    to = bpy.data.objects.new("看板テキスト", tc)
    c_props.objects.link(to)
    to.location = (0, 6.7, 10.6)
    to.rotation_euler = Euler((math.radians(90), 0, 0))
    reg(to, "テキストオブジェクト（Extrude 0.08 + Bevel）。発光材質。名前は日本語", True, "看板の文字（見える）", A_emit(SIGN),
        material="M_Sign_Neon")

    # --- バナー（アルファ付き画像）
    for k, (sgn, y) in enumerate(((-1, -3.0), (-1, 2.0), (1, -3.0), (1, 2.0))):
        bm = bm_new()
        bm_plane(bm, 2.4, 2.4)
        o = finish_mesh("Banner_Logo_%02d" % (k + 1), bm, c_props, M['banner'],
                        loc=(sgn * 12.3, y, 6.0), smooth=False, recalc=False)
        o.rotation_euler = Euler((math.radians(90), 0, math.radians(90 if sgn < 0 else -90)))
        reg(o, "平面 + アルファ付き PNG（星形に抜いたロゴ）。Image の Alpha を Principled の Alpha に接続、ブレンドモード=ブレンド",
            True, "壁際のバナー（アルファで星形に抜ける）", A_alpha_image("banner_alpha.png"), material="M_Banner_Logo")

    # --- 霧のボリューム（Volume だけの材質）
    bm = bm_new()
    bm_box(bm, (24.0, 14.0, 6.0), center=(0, 0, 0))
    fog = finish_mesh("Fog_Volume", bm, c_fx, M['fog'], loc=(0, 0.0, 4.0), smooth=False)
    reg(fog, "ステージを覆う直方体。材質は Principled Volume だけで Surface には何も繋がない（霧）。レンダーでは霧として見えるが表面は無い",
        False, "Volume だけの材質＝表面のない霧。MMD には霧が無く、箱を不透明で出すと舞台全体が灰色の箱で塞がるので出さないのが正しい（出すなら完全透明）",
        A_none(), material="M_Fog_Volume", judgment_call="霧の箱は『画面に見える』が『表面が無い』。出さないのを正解とした")

    # --- 紙吹雪（パーティクル）
    bm = bm_new()
    bm_plane(bm, 0.14, 0.09)
    piece = finish_mesh("Confetti_Piece", bm, c_gn_src, M['confetti'], smooth=False, recalc=False)
    reg(piece, "パーティクルのインスタンス元（小さな板）。除外コレクション内", False, "パーティクルの元ネタ（除外コレクション内）",
        A_color(CONF), material="M_Confetti_Pink", is_instance_source=True)
    me, _v = grid_mesh("Confetti_Emitter", 16.0, 9.0, 4, 4)
    emi = bpy.data.objects.new("Confetti_Emitter", me)
    c_fx.objects.link(emi)
    emi.location = (0, 0.0, 6.0)
    pmod = emi.modifiers.new("Confetti", 'PARTICLE_SYSTEM')
    pst = emi.particle_systems[0].settings
    pst.count = 240
    pst.frame_start = -10
    pst.frame_end = 0
    pst.lifetime = 1000
    pst.emit_from = 'FACE'
    pst.normal_factor = 0.0
    pst.effector_weights.gravity = 0.0
    pst.render_type = 'OBJECT'
    pst.instance_object = piece
    pst.particle_size = 1.0
    pst.size_random = 0.5
    pst.use_rotations = True
    pst.rotation_factor_random = 1.0
    pst.phase_factor_random = 2.0
    emi.show_instancer_for_render = False
    emi.show_instancer_for_viewport = False
    reg(emi, "平面からのパーティクル（240個・Object 表示で Confetti_Piece を複製）。エミッター自体はレンダーに出ない設定",
        True, "紙吹雪の持ち主。エミッター平面自体は見えない（appearance は none）が、複製された240枚の板が見える形。板の見た目は instance_appearance",
        A_none(), material=None, instances=240, instance_kind="particle_system", verts_override=0,
        instance_sources=["Confetti_Piece"], emitter_hidden_in_render=True,
        instance_appearance=A_color(CONF), instance_material="M_Confetti_Pink")

    # =========================================================
    # 下書き・補助物
    # =========================================================
    bm = bm_new()
    bm_box(bm, (20.0, 10.0, 1.5), center=(0, 0, 0))
    o = finish_mesh("Draft_OldStage_Box", bm, c_struct, M['draft'], loc=(0, 0, 0.75), smooth=False)
    o.hide_set(True)
    reg(o, "旧案のステージを箱で作った下書き。目のアイコンで隠してある", False,
        "目のアイコンで隠した下書き → 出ないのが正しい", A_color(DRAFT), material="M_Draft_Gray", hidden_by="eye")

    bm = bm_new()
    bm_cyl(bm, 0.22, 0.22, 1.7, segs=12, center=(0, 0, 0.85))
    bm_ico(bm, 0.12, 2, center=(0, 0, 1.8))
    o = finish_mesh("Ref_Human_Scale", bm, c_struct, M['draft'], loc=(2.0, -2.0, 1.0), smooth=True)
    o.hide_viewport = True
    reg(o, "身長の目安に置いた人形。モニターのアイコン（ビューポートで無効）で消してある", False,
        "ビューポート無効の参考物 → 出ないのが正しい", A_color(DRAFT), material="M_Draft_Gray", hidden_by="hide_viewport")

    bm = bm_new()
    bm_box(bm, (6.0, 1.0, 6.0), center=(0, 0, 0))
    o = finish_mesh("Draft_Truss_Block", bm, c_wip, M['draft'], loc=(0, 0, 3.0), smooth=False)
    reg(o, "WIP_Drafts コレクション（ビューレイヤーから除外）の中の下書きブロック", False,
        "除外した下書きコレクションの中 → 出ないのが正しい", A_color(DRAFT), material="M_Draft_Gray", hidden_by="excluded_collection")
    bm = bm_new()
    bm_box(bm, (24.0, 0.2, 0.2), center=(0, 0, 0))
    o = finish_mesh("Draft_Wall_Panel", bm, c_wip, M['draft'], loc=(0, 8.0, 6.0), smooth=False)
    reg(o, "WIP_Drafts の中の下書き", False, "除外した下書きコレクションの中 → 出ないのが正しい", A_color(DRAFT),
        material="M_Draft_Gray", hidden_by="excluded_collection")

    bm = bm_new()
    bm_box(bm, (24.0, 14.0, 12.0), center=(0, 0, 0))
    o = finish_mesh("Camera_Frame_Guide", bm, c_help, None, loc=(0, 0, 6.0), smooth=False)
    o.display_type = 'WIRE'
    o.hide_render = True
    reg(o, "ステージ全体を囲うワイヤー表示の箱。レンダーでは無効（オブジェクトの hide_render）", False,
        "レンダー無効の補助物 → 出ないのが正しい", A_none(), hidden_by="hide_render", display_type="WIRE")
    me, _v = grid_mesh("Floor_Grid_Helper", 30.0, 30.0, 30, 30)
    o = bpy.data.objects.new("Floor_Grid_Helper", me)
    c_help.objects.link(o)
    o.display_type = 'WIRE'
    reg(o, "床の目安のワイヤー格子。オブジェクト側の hide_render は無効にしておらず、入っているコレクション Helpers のレンダー無効で消えている", False,
        "コレクションがレンダー無効の補助物 → 出ないのが正しい", A_none(), hidden_by="collection_hide_render",
        display_type="WIRE")
    bm = bm_new()
    bm_box(bm, (3.0, 0.05, 3.0), center=(0, 0, 0))
    o = finish_mesh("Light_Blocker_Flag", bm, c_props, M['draft'], loc=(-6.0, 5.0, 3.0), smooth=False)
    o.visible_camera = False
    reg(o, "照明の漏れを止める黒い旗。カメラからは見えず（レイの可視性でカメラ=オフ）、影だけ落とす", False,
        "カメラに映らない影専用オブジェクト → 出ないのが正しい", A_color(DRAFT), material="M_Draft_Gray",
        hidden_by="visible_camera_off")
    e = bpy.data.objects.new("Measure_Empty", None)
    c_props.objects.link(e)
    e.empty_display_type = 'SPHERE'
    e.empty_display_size = 0.5
    e.location = (0, -4.0, 1.0)
    reg(e, "立ち位置の目印に置いた球表示の空オブジェクト（形なし）", False, "Empty（形を持たない）", A_none())

    # =========================================================
    # コレクションの状態、ワールド、レンダー設定
    # =========================================================
    lc = vl.layer_collection
    lc.children["Sources"].exclude = True
    lc.children["WIP_Drafts"].exclude = True
    bpy.data.collections["Helpers"].hide_render = True
    # 目のアイコンで隠す処理は除外後に（ビューレイヤー上のオブジェクトだけが対象）
    for r in ROWS:
        if r['extra'].get('hidden_by') == 'eye':
            r['obj'].hide_set(True)

    world = bpy.data.worlds.new("World")
    if hasattr(world, "use_nodes"): world.use_nodes = True   # 6.0 で属性ごと削除予定
    bgn = world.node_tree.nodes.get("Background")
    if bgn:
        bgn.inputs[0].default_value = (0.03, 0.032, 0.05, 1.0)
        bgn.inputs[1].default_value = 1.0
    scene.world = world
    scene.render.resolution_x = 960
    scene.render.resolution_y = 540
    scene.render.resolution_percentage = 100
    scene.frame_set(1)
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items]
    for cand in ('BLENDER_EEVEE_NEXT', 'BLENDER_EEVEE'):
        if cand in engines:
            scene.render.engine = cand
            break
    try:
        scene.eevee.taa_render_samples = 24
        scene.eevee.use_raytracing = True
    except Exception:
        pass
    return ng_crowd, ng_foam


def world_matrix(o):
    """location/rotation/scale と親から求めたワールド行列。
    ビューレイヤーに入っていない(評価されない)オブジェクトの matrix_world は更新されず単位行列のまま保存されるので、
    manifest ではこちらを使う"""
    M = o.matrix_basis.copy()
    if o.parent is not None:
        M = world_matrix(o.parent) @ o.matrix_parent_inverse @ M
    return M


def build_manifest(extra_notes):
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    vl = bpy.context.view_layer

    def expand(Mx, coll):
        for o in coll.objects:
            Mo = Mx @ Matrix.Translation(-Vector(coll.instance_offset)) @ world_matrix(o)
            if o.type == 'EMPTY' and o.instance_type == 'COLLECTION' and o.instance_collection:
                for t in expand(Mo, o.instance_collection):
                    yield t
            else:
                yield o, Mo

    def bbox_pts_of(o, Mo):
        if o.type == 'MESH':
            return [Mo @ Vector(c) for c in o.bound_box]
        return []

    def own_mesh_world(obj):
        """見える時は評価後のメッシュ（モディファイア込み・インスタンス除く）、隠れている時は元メッシュ"""
        if obj.type not in ('MESH', 'CURVE', 'FONT', 'SURFACE'):
            return None, None, None
        try:
            if obj.name in vl.objects and obj.visible_get():
                ev = obj.evaluated_get(dg)
                me = ev.to_mesh()
                Mw = np.array(ev.matrix_world)
            else:
                ev = None
                me = obj.data if obj.type == 'MESH' else None
                Mw = np.array(world_matrix(obj))
        except Exception:
            return None, None, None
        if me is None:
            return None, None, None
        nv = len(me.vertices)
        co = np.zeros(nv * 3)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        npoly = len(me.polygons)
        if ev is not None:
            ev.to_mesh_clear()
        w = co @ Mw[:3, :3].T + Mw[:3, 3]
        return (nv if npoly > 0 else 0), npoly, w

    # 細分化レンダーレベルの頂点数
    def vcount_render_subsurf(obj):
        mods = [m for m in obj.modifiers if m.type == 'SUBSURF']
        if not mods:
            return None
        old = [(m, m.levels) for m in mods]
        for m in mods:
            m.levels = m.render_levels
        bpy.context.view_layer.update()
        dg2 = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg2)
        me = ev.to_mesh()
        n = len(me.vertices)
        ev.to_mesh_clear()
        for m, lv in old:
            m.levels = lv
        bpy.context.view_layer.update()
        return n

    # 評価済みインスタンスの数と頂点
    inst_cnt = {}
    inst_vert = {}
    for inst in dg.object_instances:
        if inst.is_instance and inst.parent is not None:
            key = inst.parent.original.name
            inst_cnt[key] = inst_cnt.get(key, 0) + 1
            io = inst.object
            if io.type == 'MESH':
                inst_vert[key] = inst_vert.get(key, 0) + len(io.data.vertices)

    objects = []
    tot_base = 0
    tot_with_inst = 0
    for r in ROWS:
        obj = r['obj']
        ex = dict(r['extra'])
        row = {"name": obj.name, "type": obj.type, "technique": r['technique'],
               "should_export": bool(r['export']), "why": r['why'], "appearance": r['appearance']}
        if r['material']:
            row["material"] = r['material']
        # --- 頂点数と中心
        nv, npoly, w = own_mesh_world(obj)
        center = None
        count = 0
        if w is not None and len(w):
            center = (w.min(axis=0) + w.max(axis=0)) / 2
            count = nv
        if obj.type == 'EMPTY' and obj.instance_type == 'COLLECTION' and obj.instance_collection:
            pts = []
            nverts_leaf = 0
            leaves = list(expand(world_matrix(obj), obj.instance_collection))
            for o, Mo in leaves:
                pts += bbox_pts_of(o, Mo)
                if o.type == 'MESH':
                    nverts_leaf += len(o.data.vertices)
            if pts:
                a = np.array([[p.x, p.y, p.z] for p in pts])
                center = (a.min(axis=0) + a.max(axis=0)) / 2
            row["leaf_mesh_count"] = len([1 for o, _ in leaves if o.type == 'MESH'])
            count = nverts_leaf
            ex['leaf_vertex_count'] = nverts_leaf
        elif obj.type in ('EMPTY', 'LIGHT', 'CAMERA'):
            center = np.array(world_matrix(obj).translation)
        elif obj.type == 'CURVE' and center is None:
            pts = [world_matrix(obj) @ Vector((p.co.x, p.co.y, p.co.z)) for sp in obj.data.splines
                   for p in (sp.bezier_points if sp.type == 'BEZIER' else sp.points)]
            if pts:
                a = np.array([[p.x, p.y, p.z] for p in pts])
                center = (a.min(axis=0) + a.max(axis=0)) / 2
        if center is None:
            center = np.array(world_matrix(obj).translation)
        if ex.get('verts_override') is not None:
            count = ex.pop('verts_override')
        row["world_bbox_center"] = [round(float(x), 3) for x in center]
        row["approx_vertex_count"] = int(count)
        # --- インスタンス
        n_inst = r['instances']
        kind = ex.get('instance_kind')
        if kind in ('geometry_nodes',):
            n_inst = inst_cnt.get(obj.name, 0)
            row["instances_total_vertices"] = int(inst_vert.get(obj.name, 0))
        elif kind == 'particle_system':
            row["instances_total_vertices"] = 240 * 4
        if n_inst is not None:
            row["instances"] = int(n_inst)
        # --- 細分化
        rv = vcount_render_subsurf(obj)
        if rv is not None:
            row["approx_vertex_count_render"] = int(rv)
        for k, v in ex.items():
            row[k] = v
        tot_base += int(count) if (row["should_export"] and obj.type != 'EMPTY') else 0
        if row["should_export"]:
            if obj.type == 'EMPTY':
                tot_with_inst += int(ex.get('leaf_vertex_count', 0))
            else:
                tot_with_inst += int(count) + int(row.get("instances_total_vertices", 0))
        objects.append(row)

    man = {
        "stage": "live",
        "title": "ライブ・クラブステージ（散布・LED・トラス・入れ子スピーカー・ガラス・霧・ミラーボール入り）",
        "blender_version": BV_STR,
        "objects": objects,
        "totals": {
            "object_count": len(objects),
            "exported_object_count": len([o for o in objects if o["should_export"]]),
            "vertices_own_meshes_only": tot_base,
            "vertices_including_instances": tot_with_inst,
            "meaning": "own_meshes_only=出す対象のメッシュ本体の頂点数合計（インスタンスの複製分と空オブジェクトの中身は含めない）。including_instances=GN/パーティクルの複製分とコレクションインスタンスの末端メッシュの頂点も足した数（評価後・ビューポートの細分化レベル）"
        },
        "notes": NOTES + extra_notes,
    }
    return man


def main():
    build_wedge_lib()
    ng_crowd, ng_foam = build_stage()
    notes_extra = [
        "rgb は Blender の材質に入れた値そのまま（Base Color や Emission の default_value、リニア）。rgb_srgb は見た目の sRGB に直した値。プロシージャル/頂点カラーの dominant_rgb も同じ2つ組で、色の平均か最大面積の色の目安（厳密な値ではない）",
        "world_bbox_center は『そのオブジェクト自身のメッシュ（モディファイア適用後・GN やパーティクルの複製分は除く）』のワールド境界ボックスの中心。コレクションインスタンスの Empty だけは、入れ子の末端メッシュ全部の境界ボックス中心。ライト・カメラ・ガイドの Empty は位置",
        "approx_vertex_count は同じ基準でのビューポート評価後の頂点数（面を持たないワイヤーだけのものは 0）。Subdivision のあるものは approx_vertex_count_render にレンダーレベルでの数を併記。instances_total_vertices は複製元メッシュの頂点数 × 複製数",
        "instances の意味: GN 散布・パーティクルは複製された個数。コレクションインスタンスの Empty は『その Empty 1つが画面に出す末端メッシュの個数』（入れ子を展開した数）。leaf_mesh_count も同じ数",
        "should_export の基準: 画面に見えていて形を持つものは true。ライト・カメラ・形のない Empty・目/モニターのアイコンやレンダー無効・除外コレクションで消した下書き・面を持たないガイドカーブは false。インスタンスの『並べた元』のオブジェクトは除外コレクションの中にあるので別行で false",
        "Fog_Volume（Volume だけの材質）は判断が割れる例。表面が無く MMD に霧は無いので『出さないのが正解』にしてある（judgment_call 欄に明記）",
        "LED_Main は『画像 → Emission シェーダ』、LED_Side_L は『Principled の Base Color と Emission に同じ画像』、LED_Side_R と LED_Strip と Neon は『単色 Emission』。制作者はこの3通りを使い分けるのでどれも作った",
        "ミラーボールは細分化7のアイコスフィア（約4万頂点）をフラットシェード。『ビューポートは軽く、レンダーで細分化』の DJ_Booth と併せて、頂点数の扱いを試す",
        "スピーカーは Stack(Cab×3) → Cab(Body+Driver×2) → Driver(Cone+Cap) の3段入れ子のコレクションインスタンスで、R 側と FrontFill_R は X スケールが負（ミラー配置）。Wedge_Monitor は別 .blend（wedge_lib.blend）からのリンク",
        "トラスは『1スパン分のメッシュ + Array(Fit Curve) + Curve モディファイア』。元メッシュだけ見るとトラス全体にならない。ガイドカーブ（Truss_Path_*）は面を持たないので出さない",
        "親子: Truss_Group(0,1,0.5) と Screen_Group(0,7,0) は親の Empty。子の位置はローカル値なので、ワールドでは親の位置が足される（world_bbox_center はワールド値）",
        "画像（textures/*.png）は模様で区別できる: led_main=マゼンタ→シアンのグラデ+同心円+白いバー（左上赤・右上黄）、led_side=橙/紫の斜めストライプ、floor_tile=グレー/ティールの市松+黄の菱形（左上に赤点）、deck_planks=茶色の板目、grille=黒地に丸穴+橙の枠、banner_alpha=星形に抜いたロゴ（アルファ付き）",
        "ビーム（Beam_*）は半透明（アルファ 0.15）。ガラスは透過（Transmission）で、同じ『透明』でも作り方が違う",
        "隠し方は6通り入れてある: ①目のアイコンだけ(Draft_OldStage_Box) ②モニターのアイコンだけ(Ref_Human_Scale) ③カメラのアイコン(Camera_Frame_Guide) ④コレクションごとレンダー無効(Floor_Grid_Helper が入っている Helpers) ⑤ビューレイヤーから除外したコレクション(WIP_Drafts と、インスタンスの元を置いた Sources) ⑥カメラレイの可視性オフ(Light_Blocker_Flag)。注意: ①と②は Blender の最終レンダーには効かず、レンダーすると写ってしまう。制作者の意図は『ステージの一部ではない下書き/参考物』なので should_export=false。render.png はこの2つだけレンダーからも外して撮ってある",
        "ビューレイヤーから除外したコレクションの中で、どこからも参照されていないオブジェクト(Draft_Truss_Block, Draft_Wall_Panel)は評価されないので、保存された matrix_world が単位行列のまま（位置は location/rotation/scale にだけ入っている）。manifest の world_bbox_center は location 側から求めた本当の位置。インスタンスの元(Sources 配下)は参照されて評価されるので matrix_world も正しい",
        "Light_Blocker_Flag は『カメラから見えない（レイの可視性）が影は落とす』旗。見た目には現れないので should_export=false",
    ]
    ndiff = []
    if BV >= (5, 0, 0):
        ndiff.append("5.x ではレンダーエンジンの識別子が BLENDER_EEVEE（4.2 は BLENDER_EEVEE_NEXT）。スクリプト側で存在する方を選んでいる")
    else:
        ndiff.append("4.2 では EEVEE Next（BLENDER_EEVEE_NEXT）を使う")
    man = build_manifest(notes_extra + ndiff)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH, relative_remap=True, compress=False)
    for bak in (BLEND_PATH + "1", LIB_PATH + "1"):      # 上書き保存で出来る .blend1 は残さない
        if os.path.exists(bak):
            os.remove(bak)
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    print("OK live.blend: objects=%d exported=%d verts_own=%d verts_incl=%d" % (
        man["totals"]["object_count"], man["totals"]["exported_object_count"],
        man["totals"]["vertices_own_meshes_only"], man["totals"]["vertices_including_instances"]))


main()
