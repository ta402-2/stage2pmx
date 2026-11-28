# -*- coding: utf-8 -*-
"""make_room.py -- 初見テスト用ステージ「教室」を作る (Blender 4.2 / 5.2 両対応)

使い方:
  <Blender> -b --factory-startup -P make_room.py -- <出力フォルダ> [--render]

出力 (<出力フォルダ>):
  room.blend              本体。画像は全部 .blend にパック (元の場所は無くなった想定)
  library_shelf.blend     リンク元 (本棚コレクション)。画像は外部ファイル (textures/)
  textures/               リンク元が使う外部画像
  reference_textures/     パック済み画像の元ファイル (答え合わせ用。変換ツールは見ないこと)
  manifest.json           何がどう作ってあるかの答え (should_export 付き)
  render.png              --render を付けたときだけ (960x540)

制作者が普通にやる作り方を、手で組んだようにそのままスクリプト化してある。
"""
import bpy
import bmesh
import sys
import os
import json
import math
import random
import subprocess
from mathutils import Vector, Matrix, Euler
import numpy as np

# --------------------------------------------------------------------------
# 引数
# --------------------------------------------------------------------------
_argv = sys.argv
ARGS = _argv[_argv.index('--') + 1:] if '--' in _argv else []
LIB_ONLY = '--lib' in ARGS
DO_RENDER = '--render' in ARGS
_pos = [a for a in ARGS if not a.startswith('--')]
OUT = os.path.abspath(_pos[0]) if _pos else os.path.abspath('room_out')
TEX_DIR = os.path.join(OUT, 'textures')
REF_DIR = os.path.join(OUT, 'reference_textures')
LIB_BLEND = os.path.join(OUT, 'library_shelf.blend')
ROOM_BLEND = os.path.join(OUT, 'room.blend')
VER = bpy.app.version_string
BV = bpy.app.version
os.makedirs(OUT, exist_ok=True)

random.seed(11)


def lin(c):
    """sRGB(0-1) -> 線形。制作者はカラーピッカー(sRGB)で色を選ぶので、その値で指定する。"""
    out = []
    for v in c:
        out.append(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4)
    return tuple(out)


def clear_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights,
                 bpy.data.collections, bpy.data.images, bpy.data.curves, bpy.data.armatures,
                 bpy.data.worlds):
        for d in list(coll):
            coll.remove(d)


# --------------------------------------------------------------------------
# 画像 (模様はスクリプト内で numpy 生成。模様で区別できるようにしてある)
# --------------------------------------------------------------------------
def _rng(seed):
    return np.random.default_rng(seed)


def vnoise(w, h, gx, gy, seed):
    r = _rng(seed).random((gy + 2, gx + 2)).astype(np.float32)
    xs = np.linspace(0, gx, w, endpoint=False, dtype=np.float32)
    ys = np.linspace(0, gy, h, endpoint=False, dtype=np.float32)
    x0 = xs.astype(int)
    y0 = ys.astype(int)
    fx = xs - x0
    fy = ys - y0
    fx = fx * fx * (3 - 2 * fx)
    fy = fy * fy * (3 - 2 * fy)
    a = r[y0][:, x0]
    b = r[y0][:, x0 + 1]
    c = r[y0 + 1][:, x0]
    d = r[y0 + 1][:, x0 + 1]
    top = a + (b - a) * fx[None, :]
    bot = c + (d - c) * fx[None, :]
    return top + (bot - top) * fy[:, None]


def mix(c1, c2, t):
    c1 = np.asarray(c1, np.float32)
    c2 = np.asarray(c2, np.float32)
    return c1 + (c2 - c1) * t[..., None]


def finish(rgb, alpha=None):
    h, w = rgb.shape[:2]
    out = np.ones((h, w, 4), np.float32)
    out[..., :3] = np.clip(rgb, 0, 1)
    if alpha is not None:
        out[..., 3] = alpha
    return out


def _uv(w, h=None):
    h = h or w
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return (xx + 0.5) / w, (yy + 0.5) / h


def _frac(x):
    return x - np.floor(x)


def _flat(w, c, h=None):
    h = h or w
    return np.zeros((h, w, 3), np.float32) + np.asarray(c, np.float32)


def g_wood(w, c1, c2, planks, vertical=False, seed=1, gap=0.015):
    u, v = _uv(w)
    pid = np.floor(v * planks).astype(int)
    rnd = _rng(seed).random(planks + 1).astype(np.float32)
    n = vnoise(w, w, 3, 28, seed + 5) * 0.6 + vnoise(w, w, 6, 90, seed + 9) * 0.4
    t = np.clip(0.15 + 0.55 * n + rnd[pid] * 0.35, 0, 1)
    rgb = mix(c1, c2, t)
    if gap > 0:
        fv = _frac(v * planks)
        line = (fv < gap) | (fv > 1 - gap) | (_frac(u * 2 + rnd[pid]) < 0.008)
        rgb[line] *= 0.4
    if vertical:
        rgb = rgb.transpose(1, 0, 2).copy()
    return finish(rgb)


def g_plaster(w, base, seed=2):
    n = vnoise(w, w, 12, 12, seed) * 0.6 + vnoise(w, w, 64, 64, seed + 1) * 0.4
    return finish(mix(np.array(base) * 0.88, np.array(base), n))


def g_checks(w, c1, c2, n):
    u, v = _uv(w)
    m = ((np.floor(u * n) + np.floor(v * n)) % 2).astype(np.float32)
    return finish(mix(c1, c2, m))


def g_ceiling(w):
    u, v = _uv(w)
    rgb = _flat(w, [0.93, 0.93, 0.9])
    du = _frac(u * 16) - 0.5
    dv = _frac(v * 16) - 0.5
    rgb[(du * du + dv * dv) < 0.02] *= 0.72
    rgb[(_frac(u * 2) < 0.02) | (_frac(v * 2) < 0.02)] *= 0.55
    return finish(rgb)


def g_blackboard(w, seed=3):
    n = vnoise(w, w, 5, 3, seed) * 0.5 + vnoise(w, w, 40, 24, seed + 1) * 0.5
    rgb = mix([0.06, 0.2, 0.14], [0.12, 0.3, 0.22], n)
    rgb += ((vnoise(w, w, 9, 5, seed + 2) > 0.68).astype(np.float32) * 0.10)[..., None]
    return finish(rgb)


def g_door(w):
    u, v = _uv(w)
    base = g_wood(w, [0.5, 0.32, 0.18], [0.36, 0.22, 0.12], 1, vertical=True, seed=11, gap=0)[..., :3].copy()

    def rect(u0, u1, v0, v1):
        return (u > u0) & (u < u1) & (v > v0) & (v < v1)
    for (a, b, c, d) in [(0.15, 0.85, 0.08, 0.45), (0.15, 0.85, 0.55, 0.92)]:
        inner = rect(a + 0.02, b - 0.02, c + 0.02, d - 0.02)
        outer = rect(a, b, c, d)
        base[outer & ~inner] *= 0.55
        base[inner] *= 1.08
    return finish(base)


def g_map(w, seed=5):
    n = vnoise(w, w, 5, 5, seed) * 0.65 + vnoise(w, w, 14, 14, seed + 1) * 0.35
    land = n > 0.52
    rgb = np.where(land[..., None],
                   mix([0.25, 0.62, 0.28], [0.55, 0.55, 0.3], vnoise(w, w, 8, 8, seed + 3)),
                   mix([0.1, 0.3, 0.7], [0.15, 0.42, 0.8], vnoise(w, w, 6, 6, seed + 4))).astype(np.float32)
    u, v = _uv(w)
    grid = (_frac(u * 8) < 0.006) | (_frac(v * 8) < 0.006)
    rgb[grid] = rgb[grid] * 0.6 + 0.4
    return finish(rgb)


def g_bars(w):
    u, v = _uv(w)
    rgb = _flat(w, [0.96, 0.96, 0.92])
    rgb[v > 0.9] = [0.1, 0.1, 0.35]
    cols = [(0.85, 0.15, 0.15), (0.95, 0.55, 0.1), (0.95, 0.85, 0.15),
            (0.2, 0.65, 0.25), (0.15, 0.4, 0.85), (0.55, 0.25, 0.7)]
    for i, c in enumerate(cols):
        y0 = 0.08 + i * 0.135
        rgb[(v > y0) & (v < y0 + 0.09) & (u > 0.1) & (u < 0.9)] = c
    return finish(rgb)


def g_circles(w):
    u, v = _uv(w)
    r = np.hypot(u - 0.5, v - 0.5)
    return finish(mix([0.85, 0.15, 0.15], [1.0, 0.85, 0.2], 0.5 + 0.5 * np.sin(r * 55)))


def g_diag(w):
    u, v = _uv(w)
    return finish(mix([0.85, 0.1, 0.55], [0.1, 0.8, 0.85], (_frac((u + v) * 6) < 0.5).astype(np.float32)))


def g_clock(w):
    u, v = _uv(w)
    du, dv = u - 0.5, v - 0.5
    r = np.hypot(du, dv)
    ang = np.arctan2(dv, du)
    rgb = _flat(w, [0.05, 0.05, 0.05])
    rgb[r < 0.46] = [0.97, 0.97, 0.94]
    rgb[(r >= 0.46) & (r < 0.5)] = [0.15, 0.15, 0.18]
    rgb[(r > 0.36) & (r < 0.45) & (np.abs(np.sin(6 * ang)) < 0.06)] = [0.1, 0.1, 0.1]
    return finish(rgb)


def g_cork(w, seed=7):
    n = vnoise(w, w, 6, 6, seed)
    r = _rng(seed).random((w, w)).astype(np.float32)
    rgb = mix([0.62, 0.44, 0.26], [0.78, 0.58, 0.36], n)
    rgb[r > 0.93] *= 0.65
    rgb[r < 0.04] *= 1.25
    return finish(rgb)


def g_carpet(w):
    u, v = _uv(w)
    d = np.abs(_frac(u * 6) - 0.5) + np.abs(_frac(v * 6) - 0.5)
    rgb = _flat(w, [0.55, 0.12, 0.15])
    rgb[(d < 0.22) & (d > 0.12)] = [0.85, 0.7, 0.3]
    rgb[(u < 0.05) | (u > 0.95) | (v < 0.05) | (v > 0.95)] = [0.2, 0.15, 0.3]
    return finish(rgb)


def g_lace(w):
    u, v = _uv(w)
    row = np.floor(v * 14)
    uu = _frac(u * 10 + 0.5 * (row % 2))
    vv = _frac(v * 14)
    hole = np.hypot(uu - 0.5, vv - 0.5) < 0.30
    rgb = _flat(w, [0.95, 0.94, 0.88])
    alpha = np.where(hole, 0.0, 1.0).astype(np.float32)
    alpha[v < 0.05] = 1.0
    return finish(rgb, alpha)


def g_drape(w):
    u, v = _uv(w)
    m = ((0.5 + 0.5 * np.sin(u * 2 * np.pi * 7)) > 0.5).astype(np.float32)
    rgb = mix([0.1, 0.5, 0.55], [0.92, 0.88, 0.78], m) + (vnoise(w, w, 40, 40, 3) * 0.08)[..., None]
    return finish(rgb)


def g_leaf(w):
    u, v = _uv(w)
    rgb = np.zeros((w, w, 3), np.float32)
    alpha = np.zeros((w, w), np.float32)
    dx, dy = u - 0.5, v - 0.04
    for th_deg, L, W in [(-62, 0.55, 0.085), (-38, 0.72, 0.1), (-14, 0.9, 0.11), (0, 0.95, 0.12),
                         (14, 0.88, 0.11), (38, 0.7, 0.1), (62, 0.56, 0.085)]:
        th = np.radians(th_deg)
        d0, d1 = np.sin(th), np.cos(th)
        along = dx * d0 + dy * d1
        perp = dx * d1 - dy * d0
        inside = (along > 0) & ((((along - L / 2) / (L / 2)) ** 2 + (perp / W) ** 2) < 1)
        base = mix([0.08, 0.38, 0.1], [0.3, 0.65, 0.2], np.clip(along / L, 0, 1))
        rgb[inside] = base[inside]
        rgb[inside & (np.abs(perp) < 0.006)] = [0.6, 0.85, 0.45]
        alpha[inside] = 1.0
    return finish(rgb, alpha)


def g_locker(w):
    u, v = _uv(w)
    rgb = _flat(w, [0.2, 0.38, 0.68])
    rgb[(v > 0.8) & (v < 0.93) & (_frac(v * 38) < 0.45) & (u > 0.2) & (u < 0.8)] *= 0.35
    rgb[u < 0.08] = [0.8, 0.15, 0.15]
    rgb[(u > 0.97) | (v < 0.015) | (v > 0.985)] *= 0.5
    rgb[np.hypot(u - 0.82, v - 0.5) < 0.03] = [0.85, 0.85, 0.85]
    return finish(rgb)


def g_cabinet(w):
    u, v = _uv(w)
    rgb = _flat(w, [0.84, 0.85, 0.8])
    rgb[(u < 0.03) | (u > 0.97) | (v < 0.03) | (v > 0.97) | (np.abs(v - 0.5) < 0.01)] *= 0.6
    rgb[(u + v) < 0.35] = [0.95, 0.65, 0.1]
    return finish(rgb)


def g_bin(w, c):
    u, v = _uv(w)
    rgb = _flat(w, c)
    du, dv = _frac(u * 6) - 0.5, _frac(v * 6) - 0.5
    rgb[(du * du + dv * dv) < 0.03] = [0.97, 0.97, 0.97]
    rgb[(u < 0.04) | (u > 0.96) | (v < 0.04) | (v > 0.96)] *= 0.6
    return finish(rgb)


def g_marble(w):
    u, v = _uv(w)
    n = vnoise(w, w, 4, 4, 21) * 0.7 + vnoise(w, w, 12, 12, 22) * 0.3
    rgb = mix([0.93, 0.93, 0.95], [0.82, 0.83, 0.88], vnoise(w, w, 7, 7, 23))
    rgb[np.abs(np.sin((u * 2.5 + n * 4.0) * np.pi)) < 0.05] = [0.45, 0.47, 0.55]
    return finish(rgb)


def g_book(w, c, band):
    u, v = _uv(w)
    rgb = _flat(w, c)
    rgb[(v > 0.52) & (v < 0.7) & (u > 0.12)] = band
    rgb[u < 0.1] *= 0.6
    rgb[np.hypot(u - 0.55, v - 0.25) < 0.08] = band
    return finish(rgb)


def g_outside(w, h):
    u, v = _uv(w, h)
    rgb = mix([0.88, 0.94, 1.0], [0.4, 0.65, 0.95], v)
    cl = np.clip((vnoise(w, h, 6, 3, 31) - 0.55) * 3, 0, 1) * (v > 0.4)
    rgb = rgb * (1 - cl[..., None] * 0.9) + cl[..., None] * 0.9
    h2 = 0.34 + 0.05 * np.sin(u * 2 * np.pi * 2 + 0.7)
    rgb = np.where((v < h2)[..., None], np.array([0.35, 0.55, 0.5], np.float32), rgb)
    h1 = 0.24 + 0.04 * np.sin(u * 2 * np.pi * 3) + 0.025 * np.sin(u * 2 * np.pi * 9 + 1)
    ground = mix([0.25, 0.55, 0.2], [0.42, 0.72, 0.3], vnoise(w, h, 20, 6, 33))
    rgb = np.where((v < h1)[..., None], ground, rgb).astype(np.float32)
    return finish(rgb)


TEXGEN = {
    # ---- room.blend にパックする画像 ----
    'floor_wood.png': lambda: g_wood(512, [0.78, 0.55, 0.32], [0.5, 0.32, 0.16], 8, seed=1),
    'ceiling_tile.png': lambda: g_ceiling(256),
    'wall_plaster.png': lambda: g_plaster(256, [0.93, 0.9, 0.8]),
    'wainscot_green.png': lambda: g_wood(256, [0.28, 0.6, 0.42], [0.18, 0.42, 0.3], 10, vertical=True, seed=4),
    'desk_top.png': lambda: g_wood(256, [0.9, 0.74, 0.5], [0.74, 0.56, 0.34], 1, seed=6, gap=0),
    'teacher_desk_wood.png': lambda: g_wood(256, [0.38, 0.24, 0.14], [0.26, 0.15, 0.08], 1, seed=13, gap=0),
    'chair_seat.png': lambda: g_checks(128, [0.95, 0.5, 0.15], [0.1, 0.55, 0.6], 4),
    'blackboard.png': lambda: g_blackboard(512),
    'board_frame_wood.png': lambda: g_wood(256, [0.5, 0.32, 0.17], [0.32, 0.19, 0.1], 3, vertical=True, seed=8),
    'door_wood.png': lambda: g_door(256),
    'poster_map.png': lambda: g_map(512),
    'poster_rules.png': lambda: g_bars(256),
    'poster_art1.png': lambda: g_circles(256),
    'poster_art2.png': lambda: g_diag(256),
    'clock_face.png': lambda: g_clock(256),
    'cork.png': lambda: g_cork(256),
    'carpet.png': lambda: g_carpet(256),
    'curtain_lace.png': lambda: g_lace(256),
    'curtain_drape.png': lambda: g_drape(256),
    'plant_leaf.png': lambda: g_leaf(256),
    'locker_blue.png': lambda: g_locker(256),
    'cabinet_front.png': lambda: g_cabinet(256),
    'bin_red.png': lambda: g_bin(128, [0.85, 0.2, 0.2]),
    'bin_green.png': lambda: g_bin(128, [0.2, 0.7, 0.3]),
    'bin_blue.png': lambda: g_bin(128, [0.2, 0.4, 0.85]),
    'pedestal_marble.png': lambda: g_marble(256),
    'outside_view.png': lambda: g_outside(512, 256),
    # ---- library_shelf.blend が使う外部画像 ----
    'shelf_wood.png': lambda: g_wood(256, [0.62, 0.42, 0.24], [0.42, 0.26, 0.13], 4, vertical=True, seed=17),
    'book_red.png': lambda: g_book(128, [0.75, 0.15, 0.15], [0.95, 0.9, 0.7]),
    'book_green.png': lambda: g_book(128, [0.15, 0.55, 0.25], [0.95, 0.95, 0.95]),
    'book_yellow.png': lambda: g_book(128, [0.92, 0.78, 0.15], [0.2, 0.2, 0.25]),
    'book_blue.png': lambda: g_book(128, [0.15, 0.3, 0.75], [0.95, 0.8, 0.2]),
    'book_purple.png': lambda: g_book(128, [0.5, 0.2, 0.65], [0.9, 0.9, 0.95]),
    'book_orange.png': lambda: g_book(128, [0.92, 0.45, 0.1], [0.15, 0.15, 0.2]),
}

IMG = {}
TEX_AVG = {}
PACK_MODE = not LIB_ONLY


def make_image(name, arr, packed):
    h, w = arr.shape[:2]
    d = REF_DIR if packed else TEX_DIR
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name)
    tmp = bpy.data.images.new('__tmp_' + name, w, h, alpha=True)
    tmp.pixels.foreach_set(arr.ravel())
    tmp.file_format = 'PNG'
    tmp.filepath_raw = path
    tmp.save()
    bpy.data.images.remove(tmp)
    img = bpy.data.images.load(path)
    img.name = name
    if packed:
        img.pack()
        # 元ファイルは別の場所に置いてあったが、もう無い (パック済みなので .blend だけで見える)
        img.filepath = '//textures/' + name
    return img


def get_img(name):
    if name in IMG:
        return IMG[name]
    arr = TEXGEN[name]()
    a = arr[..., 3:4]
    avg = (arr[..., :3] * a).sum((0, 1)) / max(float(a.sum()), 1e-6)
    TEX_AVG[name] = tuple(float(x) for x in avg)
    IMG[name] = make_image(name, arr, PACK_MODE)
    return IMG[name]


# --------------------------------------------------------------------------
# 材質
# --------------------------------------------------------------------------
MATS = {}


def _principled(mat):
    try:
        if hasattr(mat, "use_nodes"): mat.use_nodes = True   # 6.0 で属性ごと削除予定
    except Exception:
        pass
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    out.location = (500, 0)
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.location = (200, 0)
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    return nt, b, out


def _set_blend(mat, mode):
    try:
        if mode == 'CLIP':
            if hasattr(mat, 'blend_method'):
                mat.blend_method = 'CLIP'
            if hasattr(mat, 'alpha_threshold'):
                mat.alpha_threshold = 0.5
        elif mode == 'BLEND':
            if hasattr(mat, 'blend_method'):
                mat.blend_method = 'BLEND'
            if hasattr(mat, 'surface_render_method'):
                mat.surface_render_method = 'BLENDED'
            if hasattr(mat, 'shadow_method'):
                mat.shadow_method = 'NONE'
            if hasattr(mat, 'show_transparent_back'):
                mat.show_transparent_back = False
    except Exception as e:
        print('blend setting skipped:', e)


def mat_color(name, srgb, rough=0.6, metal=0.0):
    if name in MATS:
        return MATS[name]
    m = bpy.data.materials.new(name)
    nt, b, o = _principled(m)
    b.inputs['Base Color'].default_value = (*lin(srgb), 1)
    b.inputs['Roughness'].default_value = rough
    b.inputs['Metallic'].default_value = metal
    m.diffuse_color = (*lin(srgb), 1)
    MATS[name] = m
    return m


def mat_image(name, imgname, mode='UV', scale=None, rough=0.7, blend=0.2, alpha=False, emission=0.0):
    """mode: UV / BOX_GEN (UV 無し・Generated 座標の Box 投影) / BOX_OBJ (UV 無し・Object 座標の Box 投影)"""
    if name in MATS:
        return MATS[name]
    img = get_img(imgname)
    m = bpy.data.materials.new(name)
    nt, b, o = _principled(m)
    tc = nt.nodes.new('ShaderNodeTexCoord')
    tc.location = (-700, 0)
    tx = nt.nodes.new('ShaderNodeTexImage')
    tx.location = (-200, 0)
    tx.image = img
    src = {'UV': 'UV', 'BOX_GEN': 'Generated', 'BOX_OBJ': 'Object'}[mode]
    if mode != 'UV':
        tx.projection = 'BOX'
        tx.projection_blend = blend
    if scale is not None or mode != 'UV':
        mp = nt.nodes.new('ShaderNodeMapping')
        mp.location = (-450, 0)
        mp.inputs['Scale'].default_value = scale or (1, 1, 1)
        nt.links.new(tc.outputs[src], mp.inputs['Vector'])
        nt.links.new(mp.outputs['Vector'], tx.inputs['Vector'])
    else:
        nt.links.new(tc.outputs[src], tx.inputs['Vector'])
    nt.links.new(tx.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = rough
    if alpha:
        nt.links.new(tx.outputs['Alpha'], b.inputs['Alpha'])
        _set_blend(m, 'CLIP')
    if emission:
        nt.links.new(tx.outputs['Color'], b.inputs['Emission Color'])
        b.inputs['Emission Strength'].default_value = emission
    avg = TEX_AVG.get(imgname, (0.5, 0.5, 0.5))
    m.diffuse_color = (*lin(avg), 1)
    MATS[name] = m
    return m


def mat_glass(name, srgb, alpha):
    if name in MATS:
        return MATS[name]
    m = bpy.data.materials.new(name)
    nt, b, o = _principled(m)
    b.inputs['Base Color'].default_value = (*lin(srgb), 1)
    b.inputs['Alpha'].default_value = alpha
    b.inputs['Roughness'].default_value = 0.05
    _set_blend(m, 'BLEND')
    m.diffuse_color = (*lin(srgb), alpha)
    MATS[name] = m
    return m


def mat_emission_node(name, srgb, strength):
    """発光する画面: Emission シェーダーを直接つなぐ作り方。"""
    if name in MATS:
        return MATS[name]
    m = bpy.data.materials.new(name)
    try:
        if hasattr(m, "use_nodes"): m.use_nodes = True   # 6.0 で属性ごと削除予定
    except Exception:
        pass
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    out.location = (300, 0)
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = (*lin(srgb), 1)
    em.inputs['Strength'].default_value = strength
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    m.diffuse_color = (*lin(srgb), 1)
    MATS[name] = m
    return m


def mat_emission_principled(name, srgb, strength):
    """天井照明パネル: Principled の Emission を使う作り方。"""
    if name in MATS:
        return MATS[name]
    m = bpy.data.materials.new(name)
    nt, b, o = _principled(m)
    b.inputs['Base Color'].default_value = (0.9, 0.9, 0.85, 1)
    b.inputs['Emission Color'].default_value = (*lin(srgb), 1)
    b.inputs['Emission Strength'].default_value = strength
    m.diffuse_color = (*lin(srgb), 1)
    MATS[name] = m
    return m


def mat_stone(name, ramp_a, ramp_b):
    """UV 無し・ノイズで色を作る手続き型。"""
    if name in MATS:
        return MATS[name]
    m = bpy.data.materials.new(name)
    nt, b, o = _principled(m)
    tc = nt.nodes.new('ShaderNodeTexCoord')
    tc.location = (-800, 0)
    nz = nt.nodes.new('ShaderNodeTexNoise')
    nz.location = (-550, 0)
    nz.inputs['Scale'].default_value = 7.0
    nz.inputs['Detail'].default_value = 8.0
    nt.links.new(tc.outputs['Object'], nz.inputs['Vector'])
    cr = nt.nodes.new('ShaderNodeValToRGB')
    cr.location = (-300, 0)
    cr.color_ramp.elements[0].position = 0.38
    cr.color_ramp.elements[0].color = (*lin(ramp_a), 1)
    cr.color_ramp.elements[1].position = 0.62
    cr.color_ramp.elements[1].color = (*lin(ramp_b), 1)
    nt.links.new(nz.outputs['Fac'], cr.inputs['Fac'])
    nt.links.new(cr.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = 0.85
    mid = tuple((x + y) / 2 for x, y in zip(ramp_a, ramp_b))
    m.diffuse_color = (*lin(mid), 1)
    MATS[name] = m
    return m


def mat_brick(name, brick, mortar):
    if name in MATS:
        return MATS[name]
    m = bpy.data.materials.new(name)
    nt, b, o = _principled(m)
    tc = nt.nodes.new('ShaderNodeTexCoord')
    tc.location = (-700, 0)
    br = nt.nodes.new('ShaderNodeTexBrick')
    br.location = (-400, 0)
    br.inputs['Color1'].default_value = (*lin(brick), 1)
    br.inputs['Color2'].default_value = (*lin([brick[0] * 0.85, brick[1] * 0.85, brick[2] * 0.85]), 1)
    br.inputs['Mortar'].default_value = (*lin(mortar), 1)
    br.inputs['Scale'].default_value = 6.0
    nt.links.new(tc.outputs['Object'], br.inputs['Vector'])
    nt.links.new(br.outputs['Color'], b.inputs['Base Color'])
    b.inputs['Roughness'].default_value = 0.9
    m.diffuse_color = (*lin(brick), 1)
    MATS[name] = m
    return m


# --------------------------------------------------------------------------
# メッシュ部品 (bmesh)
# --------------------------------------------------------------------------
def _faces_of(verts):
    return {f for v in verts for f in v.link_faces}


def bm_box(bm, cx, cy, cz, sx, sy, sz, mi=0):
    r = bmesh.ops.create_cube(bm, size=1.0, calc_uvs=False)
    vs = r['verts']
    bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=vs)
    bmesh.ops.translate(bm, vec=(cx, cy, cz), verts=vs)
    for f in _faces_of(vs):
        f.material_index = mi
    return vs


def bm_cyl(bm, cx, cy, cz, r, h, seg=24, axis='Z', mi=0, r2=None):
    res = bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=seg, radius1=r,
                                radius2=(r if r2 is None else r2), depth=h, calc_uvs=False)
    vs = res['verts']
    if axis == 'Y':
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, 'X'), verts=vs)
    elif axis == 'X':
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, 'Y'), verts=vs)
    bmesh.ops.translate(bm, vec=(cx, cy, cz), verts=vs)
    for f in _faces_of(vs):
        f.material_index = mi
    return vs


def uv_box(bm, tile=1.0):
    uvl = bm.loops.layers.uv.verify()
    bm.normal_update()
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for l in f.loops:
            c = l.vert.co
            if az >= ax and az >= ay:
                u, v = c.x, c.y
            elif ax >= ay:
                u, v = c.y, c.z
            else:
                u, v = c.x, c.z
            l[uvl].uv = (u / tile, v / tile)


def uv_fit(bm, nrm, mi=None):
    """法線が nrm を向く面を、面ごとに 0..1 いっぱいに貼る (ポスター・黒板など)。"""
    uvl = bm.loops.layers.uv.verify()
    bm.normal_update()
    n0 = Vector(nrm).normalized()
    up = Vector((0, 0, 1)) if abs(n0.z) < 0.9 else Vector((0, 1, 0))
    fwd = -n0
    right = fwd.cross(up).normalized()
    tup = right.cross(fwd).normalized()
    for f in bm.faces:
        if f.normal.dot(n0) > 0.9 and (mi is None or f.material_index == mi):
            pts = [(l.vert.co.dot(right), l.vert.co.dot(tup)) for l in f.loops]
            a0, a1 = min(p[0] for p in pts), max(p[0] for p in pts)
            b0, b1 = min(p[1] for p in pts), max(p[1] for p in pts)
            for l, p in zip(f.loops, pts):
                l[uvl].uv = ((p[0] - a0) / ((a1 - a0) or 1.0), (p[1] - b0) / ((b1 - b0) or 1.0))


def finalize(bm, name, uv=None, fits=(), smooth=False):
    bm.normal_update()
    if uv:
        uv_box(bm, uv)
    for nrm, mi in fits:
        uv_fit(bm, nrm, mi)
    if smooth:
        for f in bm.faces:
            f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def mesh_boxes(name, parts, uv=None, fits=(), smooth=False):
    bm = bmesh.new()
    for p in parts:
        bm_box(bm, *p[:6], mi=(p[6] if len(p) > 6 else 0))
    return finalize(bm, name, uv, fits, smooth)


def mesh_grid(name, ymin, ymax, zmin, zmax, nx, nz):
    """X=0 の面に張った nx*nz の格子 (+X 向き)。UV は 0..1。カーテン用。"""
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new('UVMap')
    vs = [[bm.verts.new((0.0, ymin + (ymax - ymin) * i / nx, zmin + (zmax - zmin) * j / nz))
           for i in range(nx + 1)] for j in range(nz + 1)]
    for j in range(nz):
        for i in range(nx):
            f = bm.faces.new((vs[j][i], vs[j][i + 1], vs[j + 1][i + 1], vs[j + 1][i]))
            for l, (ii, jj) in zip(f.loops, ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))):
                l[uvl].uv = (ii / nx, jj / nz)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def mesh_plant(name, w=0.7, h=0.7):
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new('UVMap')
    for ang in (0.0, math.pi / 3, 2 * math.pi / 3):
        dx, dy = math.cos(ang) * w / 2, math.sin(ang) * w / 2
        v0 = bm.verts.new((-dx, -dy, 0))
        v1 = bm.verts.new((dx, dy, 0))
        v2 = bm.verts.new((dx, dy, h))
        v3 = bm.verts.new((-dx, -dy, h))
        f = bm.faces.new((v0, v1, v2, v3))
        for l, uv in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
            l[uvl].uv = uv
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    return me


def mesh_sphere_rock(name, u_seg, v_seg, seed=5):
    """約 20 万頂点のごつごつした石 (UV 無し・手続き型材質で色付け)。"""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=u_seg, v_segments=v_seg, radius=1.0, calc_uvs=False)
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    d = co / np.maximum(np.linalg.norm(co, axis=1, keepdims=True), 1e-9)
    rng = _rng(seed)
    ph = rng.random((6, 3)) * 6.28
    fr = rng.random((6, 3)) * 5 + 2
    disp = np.zeros(n, np.float32)
    for k in range(6):
        disp += np.sin(d[:, 0] * fr[k, 0] * 2 + ph[k, 0]) * np.sin(d[:, 1] * fr[k, 1] * 2 + ph[k, 1]) * \
            np.sin(d[:, 2] * fr[k, 2] * 2 + ph[k, 2]) * (0.07 / (1 + k * 0.6))
    disp += 0.012 * np.sin(d[:, 0] * 45) * np.sin(d[:, 2] * 38 + 1.0)
    out = d * (1.0 + disp)[:, None]
    me.vertices.foreach_set('co', out.astype(np.float32).ravel())
    me.update()
    return me


# --------------------------------------------------------------------------
# マニフェスト用の登録
# --------------------------------------------------------------------------
ROWS = {}


def A_img(name):
    return {'type': 'image', 'image': name}


def A_col(rgb):
    return {'type': 'color', 'rgb': [round(float(x), 3) for x in rgb]}


def A_proc(rgb):
    return {'type': 'procedural', 'dominant_rgb': [round(float(x), 3) for x in rgb]}


def A_trans(alpha, rgb):
    return {'type': 'transparent', 'alpha': alpha, 'rgb': [round(float(x), 3) for x in rgb]}


def A_alpha(name):
    return {'type': 'alpha_image', 'image': name}


def A_emis(rgb):
    return {'type': 'emission', 'rgb': [round(float(x), 3) for x in rgb]}


A_NONE = {'type': 'none'}


def reg(o, tech, exp, why, app=None, **extra):
    ROWS[o.name] = {'obj': o, 'technique': tech, 'should_export': exp, 'why': why,
                    'appearance': app or A_NONE, 'extra': extra}
    return o


def new_obj(name, data, coll, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), parent=None, mats=None):
    o = bpy.data.objects.new(name, data)
    coll.objects.link(o)
    o.location = loc
    o.rotation_euler = rot
    o.scale = scale
    if parent is not None:
        o.parent = parent  # 逆行列は単位 (= Ctrl+P "Without Inverse" 相当)
    if mats and data is not None and hasattr(data, 'materials') and len(data.materials) == 0:
        for m in mats:
            data.materials.append(m)
    return o


def parent_keep(child, parent):
    """Ctrl+P (Keep Transform 相当): 親の逆行列を入れて見た目の位置を保つ。"""
    bpy.context.view_layer.update()
    child.parent = parent
    child.matrix_parent_inverse = parent.matrix_world.inverted()


def new_empty(name, coll, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), parent=None, size=0.25, disp='PLAIN_AXES'):
    e = bpy.data.objects.new(name, None)
    coll.objects.link(e)
    e.empty_display_type = disp
    e.empty_display_size = size
    e.location = loc
    e.rotation_euler = rot
    e.scale = scale
    if parent is not None:
        e.parent = parent
    return e


def deg(*a):
    return tuple(math.radians(x) for x in a)


# --------------------------------------------------------------------------
# リンク元 (別 .blend) を作る: 本棚コレクション
# --------------------------------------------------------------------------
def build_library():
    clear_scene()
    bpy.context.preferences.filepaths.save_version = 0
    sc = bpy.context.scene
    coll = bpy.data.collections.new('LIB_Bookshelf')
    sc.collection.children.link(coll)
    wood = mat_image('LibShelf_Wood', 'shelf_wood.png', 'UV')
    parts = [
        (-0.585, 0, 0.8, 0.03, 0.3, 1.6), (0.585, 0, 0.8, 0.03, 0.3, 1.6),
        (0, 0, 0.015, 1.2, 0.3, 0.03), (0, 0, 1.585, 1.2, 0.3, 0.03),
        (0, 0, 0.45, 1.14, 0.3, 0.025), (0, 0, 0.85, 1.14, 0.3, 0.025), (0, 0, 1.25, 1.14, 0.3, 0.025),
        (0, 0.14, 0.8, 1.14, 0.02, 1.6),
    ]
    me = mesh_boxes('LibShelf_Frame_mesh', parts, uv=0.6)
    o = new_obj('LibShelf_Frame', me, coll, mats=[wood])
    book_imgs = ['book_red.png', 'book_green.png', 'book_yellow.png', 'book_blue.png', 'book_purple.png', 'book_orange.png']
    rows_z = [0.03 + 0.0125, 0.45 + 0.0125, 0.85 + 0.0125, 1.25 + 0.0125]
    k = 0
    rnd = random.Random(3)
    for zi, z0 in enumerate(rows_z[:3]):
        x = -0.5
        for bi in range(4):
            k += 1
            t = rnd.uniform(0.035, 0.06)
            hgt = rnd.uniform(0.22, 0.34)
            dep = 0.2
            bm = bmesh.new()
            bm_box(bm, 0, 0, hgt / 2, t, dep, hgt)
            me = finalize(bm, 'LibBook_%02d_mesh' % k, uv=0.3, fits=[((0, -1, 0), None)])
            img = book_imgs[(k - 1) % len(book_imgs)]
            m = mat_image('LibBook_' + img.split('.')[0], img, 'UV')
            bo = new_obj('LibBook_%02d' % k, me, coll, loc=(x + t / 2, -0.02, z0), mats=[m])
            if k % 5 == 0:
                bo.rotation_euler = deg(0, 12, 0)  # 1冊だけ傾けて立てかけてある
            x += t + rnd.uniform(0.005, 0.09)
    coll.instance_offset = (0, 0, 0)
    bpy.ops.wm.save_as_mainfile(filepath=LIB_BLEND, compress=False)
    try:
        bpy.ops.file.make_paths_relative()
    except Exception as e:
        print('make_paths_relative failed', e)
    bpy.ops.wm.save_as_mainfile(filepath=LIB_BLEND, compress=False)
    print('LIBRARY BUILT', LIB_BLEND, 'objects', len(coll.objects))


# --------------------------------------------------------------------------
# 教室を作る
# --------------------------------------------------------------------------
def build_room():
    clear_scene()
    sc = bpy.context.scene
    bpy.context.preferences.filepaths.save_version = 0  # .blend1 を作らない (メモリ上の設定のみ)
    bpy.ops.wm.save_as_mainfile(filepath=ROOM_BLEND, compress=False)  # 相対パス(リンク)のため先に保存

    def mk_coll(name):
        c = bpy.data.collections.new(name)
        sc.collection.children.link(c)
        return c

    C_shell = mk_coll('Room_Shell')
    C_furn = mk_coll('Furniture')
    C_win = mk_coll('Windows_Curtains')
    C_deco = mk_coll('Wall_Decor')
    C_props = mk_coll('Props')
    C_hier = mk_coll('Imported_Groups')
    C_link = mk_coll('Linked_Library')
    C_light = mk_coll('Lighting_Camera')
    C_help = mk_coll('Helpers')
    C_src = mk_coll('SRC_Plant')
    C_wip = mk_coll('WIP_Drafts')

    # ---------- 材質 ----------
    M = {}
    M['floor'] = mat_image('Floor_Wood', 'floor_wood.png', 'UV', rough=0.45)
    M['ceiling'] = mat_image('Ceiling_Tile', 'ceiling_tile.png', 'UV', rough=0.9)
    M['wall_obj'] = mat_image('Wall_Plaster_BoxObject', 'wall_plaster.png', 'BOX_OBJ', scale=(0.667, 0.667, 0.667), rough=0.95)
    M['wall_gen'] = mat_image('Wall_Plaster_BoxGenerated', 'wall_plaster.png', 'BOX_GEN', scale=(6.2, 1.0, 2.0), rough=0.95)
    M['wall_uv'] = mat_image('Wall_Plaster_UV', 'wall_plaster.png', 'UV', rough=0.95)
    M['wainscot'] = mat_image('Wainscot_Green', 'wainscot_green.png', 'UV', rough=0.6)
    M['base_col'] = mat_color('Baseboard_Brown', (0.36, 0.25, 0.17), 0.5)
    M['frame_col'] = mat_color('DoorFrame_DarkWood', (0.3, 0.2, 0.12), 0.5)
    M['door'] = mat_image('Door_Wood', 'door_wood.png', 'UV', rough=0.55)
    M['door_glass'] = mat_glass('Door_Glass', (0.75, 0.88, 0.95), 0.3)
    M['metal'] = mat_color('Metal_Silver', (0.78, 0.78, 0.8), 0.25, 1.0)
    M['brass'] = mat_color('Metal_Brass', (0.85, 0.65, 0.2), 0.3, 1.0)
    M['board'] = mat_image('Blackboard', 'blackboard.png', 'UV', rough=0.85)
    M['board_frame'] = mat_image('Board_Frame_Wood', 'board_frame_wood.png', 'UV', rough=0.5)
    M['tray'] = mat_color('Chalk_Tray_Gray', (0.55, 0.55, 0.58), 0.6)
    M['chalk_text'] = mat_color('Chalk_White', (0.95, 0.95, 0.9), 0.95)
    M['eraser'] = mat_color('Eraser_Felt', (0.2, 0.2, 0.55), 1.0)
    M['win_frame'] = mat_color('Window_Frame_White', (0.92, 0.92, 0.9), 0.4)
    M['win_glass'] = mat_glass('Window_Glass', (0.6, 0.8, 0.95), 0.25)
    M['lace'] = mat_image('Curtain_Lace_AlphaClip', 'curtain_lace.png', 'UV', alpha=True, rough=0.9)
    M['drape'] = mat_image('Curtain_Drape', 'curtain_drape.png', 'UV', rough=0.95)
    M['sky'] = mat_image('Outside_View', 'outside_view.png', 'UV', rough=1.0, emission=0.9)
    M['poster_rules'] = mat_image('Poster_Rules', 'poster_rules.png', 'UV')
    M['poster_map'] = mat_image('Poster_Map', 'poster_map.png', 'UV')
    M['poster_art1'] = mat_image('Poster_Art1', 'poster_art1.png', 'UV')
    M['poster_art2'] = mat_image('Poster_Art2', 'poster_art2.png', 'UV')
    M['cork'] = mat_image('Cork_Board', 'cork.png', 'UV', rough=0.95)
    M['clock_body'] = mat_color('Clock_Body_Black', (0.08, 0.08, 0.1), 0.4)
    M['clock_face'] = mat_image('Clock_Face', 'clock_face.png', 'UV', rough=0.3)
    M['clock_hand'] = mat_color('Clock_Hand', (0.05, 0.05, 0.05), 0.4)
    M['disp_frame'] = mat_color('Display_Frame_Black', (0.04, 0.04, 0.05), 0.3)
    M['disp_screen'] = mat_emission_node('Display_Screen_Emission', (0.2, 0.65, 1.0), 3.0)
    M['pc_screen'] = mat_emission_node('PC_Screen_Emission', (0.85, 0.9, 1.0), 2.0)
    M['desk_top'] = mat_image('Desk_Top_Wood', 'desk_top.png', 'UV', rough=0.5)
    M['desk_frame'] = mat_color('Desk_Frame_Steel', (0.55, 0.57, 0.6), 0.35, 0.8)
    M['chair_seat'] = mat_image('Chair_Seat_Checks', 'chair_seat.png', 'UV', rough=0.8)
    M['chair_leg'] = mat_color('Chair_Leg_Steel', (0.25, 0.26, 0.3), 0.4, 0.8)
    M['teacher_wood'] = mat_image('Teacher_Desk_Walnut', 'teacher_desk_wood.png', 'UV', rough=0.4)
    M['tchair'] = mat_color('Teacher_Chair_Fabric', (0.12, 0.12, 0.16), 0.9)
    M['monitor'] = mat_color('Monitor_Body', (0.1, 0.1, 0.12), 0.4)
    M['keyboard'] = mat_color('Keyboard_Gray', (0.7, 0.7, 0.72), 0.6)
    M['carpet'] = mat_image('Rug_Carpet', 'carpet.png', 'UV', rough=1.0)
    M['cab_body'] = mat_color('Cabinet_Body_Gray', (0.78, 0.8, 0.78), 0.6)
    M['cab_door'] = mat_image('Cabinet_Door_Print', 'cabinet_front.png', 'UV', rough=0.5)
    M['cubby_frame'] = mat_color('Cubby_Frame_Birch', (0.85, 0.78, 0.6), 0.6)
    M['bin_red'] = mat_image('Bin_Red', 'bin_red.png', 'UV')
    M['bin_green'] = mat_image('Bin_Green', 'bin_green.png', 'UV')
    M['bin_blue'] = mat_image('Bin_Blue', 'bin_blue.png', 'UV')
    M['locker'] = mat_image('Locker_Blue', 'locker_blue.png', 'UV', rough=0.4)
    M['shelf_color'] = mat_color('Trophy_Shelf_Oak', (0.55, 0.4, 0.25), 0.55)
    M['gold'] = mat_color('Trophy_Gold', (0.9, 0.72, 0.15), 0.25, 1.0)
    M['ball'] = mat_color('Ball_Red', (0.85, 0.12, 0.12), 0.35)
    M['ladder'] = mat_color('Ladder_Yellow', (0.85, 0.7, 0.15), 0.5)
    M['marble'] = mat_image('Pedestal_Marble', 'pedestal_marble.png', 'UV', rough=0.25)
    M['stone'] = mat_stone('Rock_Procedural', (0.30, 0.27, 0.24), (0.55, 0.50, 0.44))
    M['brick'] = mat_brick('Planter_Brick_Procedural', (0.6, 0.25, 0.18), (0.8, 0.78, 0.75))
    M['pot'] = mat_color('Pot_Terracotta', (0.75, 0.38, 0.22), 0.7)
    M['leaf'] = mat_image('Plant_Leaf_AlphaClip', 'plant_leaf.png', 'UV', alpha=True, rough=0.7)
    M['light_panel'] = mat_emission_principled('Ceiling_Light_Emission', (1.0, 0.98, 0.9), 8.0)
    M['projector'] = mat_color('Projector_White', (0.9, 0.9, 0.92), 0.4)
    M['cable'] = mat_color('Cable_Black', (0.03, 0.03, 0.03), 0.5)
    M['trash'] = mat_color('Trash_Can_Green', (0.15, 0.4, 0.25), 0.4)
    M['draft_red'] = mat_color('Draft_Red', (0.8, 0.2, 0.2), 0.8)
    M['draft_gray'] = mat_color('Draft_Gray', (0.5, 0.5, 0.5), 0.8)
    M['guide'] = mat_color('Layout_Guide_Gray', (0.4, 0.4, 0.45), 0.9)

    # ================= 部屋の殻 =================
    # 床・天井 (UV あり・タイル貼り)
    me = mesh_boxes('Floor_mesh', [(0, 0, -0.1, 9.4, 7.4, 0.2)], uv=2.0)
    reg(new_obj('Floor', me, C_shell, mats=[M['floor']]), 'UV 展開あり・板目の画像をタイル貼り', True,
        '見えている床', A_img('floor_wood.png'))
    me = mesh_boxes('Ceiling_mesh', [(0, 0, 3.1, 9.4, 7.4, 0.2)], uv=1.0)
    reg(new_obj('Ceiling', me, C_shell, mats=[M['ceiling']]), 'UV 展開あり・天井ボードの画像', True,
        '見えている天井', A_img('ceiling_tile.png'))
    # 壁: UV 無し + Box 投影
    me = mesh_boxes('Wall_Back_mesh', [(0, -3.6, 1.5, 9.4, 0.2, 3.0)])
    reg(new_obj('Wall_Back', me, C_shell, mats=[M['wall_obj']]),
        'UV 無し。Object 座標の Box 投影で漆喰画像を貼った (メッシュは世界座標で組んだまま原点 0 に置いてある)', True,
        '見えている壁', A_img('wall_plaster.png'), has_uv_expected=False)
    # 正面壁はドア開口つき
    me = mesh_boxes('Wall_Front_mesh', [(-0.85, 3.6, 1.5, 7.7, 0.2, 3.0), (4.4, 3.6, 1.5, 0.6, 0.2, 3.0),
                                         (3.6, 3.6, 2.55, 1.0, 0.2, 0.9)])
    reg(new_obj('Wall_Front', me, C_shell, mats=[M['wall_gen']]),
        'UV 無し。Generated 座標の Box 投影で漆喰画像を貼った。ドア用の開口つき', True,
        '見えている壁 (ドア開口あり)', A_img('wall_plaster.png'), has_uv_expected=False)
    # 左壁は窓の開口 (4 か所)
    ycs = [-2.55, -0.85, 0.85, 2.55]
    parts = []
    edges = [-3.7] + sum([[yc - 0.7, yc + 0.7] for yc in ycs], []) + [3.7]
    # 柱 (窓と窓の間と両端)
    for i in range(5):
        y0, y1 = edges[2 * i], edges[2 * i + 1]
        parts.append((-4.6, (y0 + y1) / 2, 1.5, 0.2, y1 - y0, 3.0))
    for yc in ycs:
        parts.append((-4.6, yc, 0.45, 0.2, 1.4, 0.9))      # 腰壁
        parts.append((-4.6, yc, 2.7, 0.2, 1.4, 0.6))       # 欄間
    me = mesh_boxes('Wall_Left_mesh', parts)
    reg(new_obj('Wall_Left', me, C_shell, mats=[M['wall_obj']]),
        'UV 無し。Object 座標の Box 投影。窓の開口 4 か所をブロックで組んだ', True,
        '見えている壁 (窓開口あり)', A_img('wall_plaster.png'), has_uv_expected=False)
    me = mesh_boxes('Wall_Right_mesh', [(4.6, 0, 1.5, 0.2, 7.4, 3.0)], uv=1.5)
    reg(new_obj('Wall_Right', me, C_shell, mats=[M['wall_uv']]), 'UV 展開あり', True,
        '見えている壁', A_img('wall_plaster.png'))
    # 腰壁 (緑の板)
    me = mesh_boxes('Wainscot_Right_mesh', [(4.49, 0, 0.45, 0.02, 7.0, 0.9)], uv=1.0)
    reg(new_obj('Wainscot_Right', me, C_shell, mats=[M['wainscot']]), '右壁の腰板 (UV あり)', True,
        '見えている腰板', A_img('wainscot_green.png'))
    me = mesh_boxes('Wainscot_Back_mesh', [(0, -3.49, 0.45, 8.6, 0.02, 0.9)], uv=1.0)
    reg(new_obj('Wainscot_Back', me, C_shell, mats=[M['wainscot']]), '奥壁の腰板 (UV あり)', True,
        '見えている腰板', A_img('wainscot_green.png'))
    # 巾木
    me = mesh_boxes('Baseboard_mesh', [(0, -3.49, 0.05, 9.0, 0.02, 0.1), (-0.75, 3.49, 0.05, 7.5, 0.02, 0.1),
                                        (4.3, 3.49, 0.05, 0.4, 0.02, 0.1), (-4.49, 0, 0.05, 0.02, 7.0, 0.1),
                                        (4.49, 0, 0.05, 0.02, 7.0, 0.1)])
    reg(new_obj('Baseboard', me, C_shell, mats=[M['base_col']]), '巾木。単色材質', True, '見えている巾木',
        A_col((0.36, 0.25, 0.17)))
    # ドア枠
    me = mesh_boxes('Door_Frame_mesh', [(3.075, 3.6, 1.075, 0.05, 0.3, 2.15), (4.125, 3.6, 1.075, 0.05, 0.3, 2.15),
                                         (3.6, 3.6, 2.125, 1.1, 0.3, 0.05)])
    reg(new_obj('Door_Frame', me, C_shell, mats=[M['frame_col']]), 'ドア枠。単色材質', True, '見えているドア枠',
        A_col((0.3, 0.2, 0.12)))

    # ================= ドア (アーマチュアのボーンに親子付け) =================
    arm = bpy.data.armatures.new('Door_Rig_Armature')
    arm_o = bpy.data.objects.new('Door_Rig', arm)
    C_shell.objects.link(arm_o)
    bpy.context.view_layer.objects.active = arm_o
    arm_o.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm.edit_bones.new('door_hinge')
    eb.head = (3.15, 3.6, 0.0)
    eb.tail = (3.15, 3.6, 2.1)
    bpy.ops.object.mode_set(mode='OBJECT')
    arm_o.select_set(False)
    reg(arm_o, 'ドアの蝶番ボーン 1 本だけのアーマチュア。ポーズでドアを約 72 度開けてある', False,
        'アーマチュア自体は面を持たない (レンダーにも写らない)。ドアのメッシュはボーン親子で開いた姿勢のまま出るのが正しい')
    door_parts = [
        (3.225, 3.6, 1.035, 0.15, 0.04, 2.05),    # 左の縦框
        (3.975, 3.6, 1.035, 0.15, 0.04, 2.05),    # 右の縦框
        (3.6, 3.6, 0.61, 0.6, 0.04, 1.2),         # 下の板 (窓の下)
        (3.6, 3.6, 1.93, 0.6, 0.04, 0.24),        # 上の板 (窓の上)
    ]
    me = mesh_boxes('Door_Panel_mesh', door_parts, uv=1.0)
    door = new_obj('Door_Panel', me, C_shell, mats=[M['door']])
    bpy.context.view_layer.update()
    door.parent = arm_o
    door.parent_type = 'BONE'
    door.parent_bone = 'door_hinge'
    bone = arm.bones['door_hinge']
    door.matrix_parent_inverse = (arm_o.matrix_world @ bone.matrix_local @ Matrix.Translation((0, bone.length, 0))).inverted()
    pb = arm_o.pose.bones['door_hinge']
    pb.rotation_mode = 'XYZ'
    pb.rotation_euler = (0.0, math.radians(-72), 0.0)
    reg(door, 'ボーン "door_hinge" に親子付け (parent_type=BONE)。ボーンのポーズで開いた姿勢', True,
        '見えているドア。ポーズ後の位置 (開いた状態) で出るのが正しい', A_img('door_wood.png'))
    me = mesh_boxes('Door_Glass_mesh', [(3.6, 3.6, 1.5, 0.6, 0.008, 0.6)])
    glass = new_obj('Door_Glass', me, C_shell, mats=[M['door_glass']])
    parent_keep(glass, door)
    reg(glass, 'ドアの小窓。アルファブレンド。ドア (ボーン親子) の子', True, '見えている小窓ガラス (半透明)',
        A_trans(0.3, (0.75, 0.88, 0.95)))
    me = mesh_boxes('Door_Handle_mesh', [(3.9, 3.575, 1.0, 0.14, 0.03, 0.03), (3.9, 3.585, 1.0, 0.04, 0.04, 0.04)])
    handle = new_obj('Door_Handle', me, C_shell, mats=[M['metal']])
    parent_keep(handle, door)
    reg(handle, '取っ手。金属材質。ドアの子 (孫階層)', True, '見えている取っ手', A_col((0.78, 0.78, 0.8)))

    # ================= 黒板 =================
    bm = bmesh.new()
    bm_box(bm, 0.2, 3.49, 1.6, 3.4, 0.02, 1.2)
    me = finalize(bm, 'Blackboard_mesh', uv=1.0, fits=[((0, -1, 0), None)])
    reg(new_obj('Blackboard', me, C_deco, mats=[M['board']]), '黒板の面。前面だけ 0..1 いっぱいに貼った UV', True,
        '見えている黒板', A_img('blackboard.png'))
    me = mesh_boxes('Board_Frame_mesh', [(0.2, 3.465, 2.25, 3.6, 0.07, 0.1), (0.2, 3.465, 0.95, 3.6, 0.07, 0.1),
                                          (-1.55, 3.465, 1.6, 0.1, 0.07, 1.4), (1.95, 3.465, 1.6, 0.1, 0.07, 1.4)], uv=0.8)
    reg(new_obj('Board_Frame', me, C_deco, mats=[M['board_frame']]), '黒板の木枠 (UV あり)', True, '見えている枠',
        A_img('board_frame_wood.png'))
    me = mesh_boxes('Chalk_Tray_mesh', [(0.2, 3.42, 0.97, 3.4, 0.1, 0.03)])
    reg(new_obj('Chalk_Tray', me, C_deco, mats=[M['tray']]), 'チョーク受け。単色', True, '見えている', A_col((0.55, 0.55, 0.58)))
    bm = bmesh.new()
    bm_cyl(bm, 0, 0, 0, 0.007, 0.08, 8, axis='X')
    me = finalize(bm, 'Chalk_mesh')
    reg(new_obj('Chalk_Piece', me, C_deco, loc=(-0.6, 3.42, 1.0), mats=[M['chalk_text']]), 'チョーク。小さな円柱', True,
        '見えている小物', A_col((0.95, 0.95, 0.9)))
    me = mesh_boxes('Eraser_mesh', [(0, 0, 0, 0.12, 0.05, 0.04)])
    reg(new_obj('Board_Eraser', me, C_deco, loc=(0.9, 3.42, 1.0), rot=deg(0, 0, 8), mats=[M['eraser']]),
        '黒板消し。単色', True, '見えている小物', A_col((0.2, 0.2, 0.55)))
    fd = bpy.data.curves.new('Board_Text_curve', 'FONT')
    fd.body = "Welcome back!\nToday: Math / Science\nHomework: p.42-43"
    fd.size = 0.17
    fd.extrude = 0.003
    fd.space_line = 1.15
    fd.align_x = 'LEFT'
    try:
        fd.align_y = 'TOP'
    except Exception:
        pass
    fd.materials.append(M['chalk_text'])
    txt = new_obj('Board_Text', fd, C_deco, loc=(-1.35, 3.47, 2.08), rot=deg(90, 0, 0))
    reg(txt, 'テキスト (FONT) オブジェクト。厚み 3mm の押し出し。標準フォントなので英数字のみ', True,
        '黒板の文字。変換されずに消えるとただの黒板になってしまう', A_col((0.95, 0.95, 0.9)))

    # ================= 窓・カーテン =================
    me_frame = []
    for i, yc in enumerate(ycs, start=1):
        parts = [(-4.6, yc - 0.675, 1.65, 0.1, 0.05, 1.5), (-4.6, yc + 0.675, 1.65, 0.1, 0.05, 1.5),
                 (-4.6, yc, 0.925, 0.1, 1.4, 0.05), (-4.6, yc, 2.375, 0.1, 1.4, 0.05),
                 (-4.6, yc, 1.65, 0.06, 0.04, 1.5), (-4.6, yc, 1.65, 0.06, 1.4, 0.04)]
        me = mesh_boxes('Window_Frame_%d_mesh' % i, parts, uv=0.5)
        reg(new_obj('Window_Frame_%d' % i, me, C_win, mats=[M['win_frame']]), '窓枠 (障子と中桟込み)。単色', True,
            '見えている窓枠', A_col((0.92, 0.92, 0.9)))
        me = mesh_boxes('Window_Glass_%d_mesh' % i, [(-4.6, yc, 1.65, 0.006, 1.3, 1.4)])
        reg(new_obj('Window_Glass_%d' % i, me, C_win, mats=[M['win_glass']]),
            '窓ガラス。Principled のアルファ 0.25・ブレンド表示 (surface_render_method=BLENDED)', True,
            '見えているガラス (半透明)', A_trans(0.25, (0.6, 0.8, 0.95)))
        me = mesh_boxes('Window_Sill_%d_mesh' % i, [(-4.45, yc, 0.9, 0.3, 1.5, 0.04)], uv=0.5)
        reg(new_obj('Window_Sill_%d' % i, me, C_win, mats=[M['win_frame']]), '窓台。単色', True, '見えている窓台',
            A_col((0.92, 0.92, 0.9)))
        # レース: シェイプキー + アルファクリップ画像
        me = mesh_grid('Curtain_Lace_%d_mesh' % i, -0.75, 0.75, -1.75, 0.0, 30, 24)
        lace = new_obj('Curtain_Lace_%d' % i, me, C_win, loc=(-4.40, yc, 2.5), mats=[M['lace']])
        lace.shape_key_add(name='Basis', from_mix=False)
        sk = lace.shape_key_add(name='Gathered', from_mix=False)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        y = co[:, 1]
        co2 = co.copy()
        co2[:, 1] = -0.75 + (y + 0.75) * 0.45
        co2[:, 0] = 0.04 * np.sin((y + 0.75) * 38) * (0.4 + 0.6 * (1 + co[:, 2] / 1.75))
        sk.data.foreach_set('co', co2.ravel())
        sk.value = 0.7
        reg(lace, 'シェイプキー (Basis + Gathered=0.7) でギャザーを寄せたレース。柄は穴あきのアルファ画像 (アルファクリップ)', True,
            '見えているカーテン。形はシェイプキーの混ぜ後・穴は抜けるのが正しい', A_alpha('curtain_lace.png'))
        # ドレープ (窓の左端)
        me = mesh_grid('Curtain_Drape_%d_mesh' % i, -0.25, 0.25, -1.8, 0.0, 12, 24)
        dr = new_obj('Curtain_Drape_%d' % i, me, C_win, loc=(-4.34, yc - 0.55, 2.5), mats=[M['drape']])
        dr.shape_key_add(name='Basis', from_mix=False)
        sk = dr.shape_key_add(name='Gathered', from_mix=False)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        co2 = co.copy()
        co2[:, 1] = co[:, 1] * 0.55
        co2[:, 0] = 0.05 * np.sin((co[:, 1] + 0.25) * 60)
        sk.data.foreach_set('co', co2.ravel())
        sk.value = 0.8
        reg(dr, 'シェイプキー (Basis + Gathered=0.8) で寄せた縞柄のカーテン', True, '見えているカーテン (シェイプキー混ぜ後の形)',
            A_img('curtain_drape.png'))
        bm = bmesh.new()
        bm_cyl(bm, 0, 0, 0, 0.012, 1.9, 12, axis='Y')
        me = finalize(bm, 'Curtain_Rod_%d_mesh' % i)
        reg(new_obj('Curtain_Rod_%d' % i, me, C_win, loc=(-4.38, yc, 2.52), mats=[M['metal']]), 'カーテンレール。細い円柱', True,
            '見えているレール', A_col((0.78, 0.78, 0.8)))
    # 窓の外の景色
    bm = bmesh.new()
    bm_box(bm, -14, 0, 5, 0.05, 40, 14)
    me = finalize(bm, 'Outside_View_mesh', uv=10.0, fits=[((1, 0, 0), None)])
    reg(new_obj('Outside_View', me, C_win, mats=[M['sky']]),
        '窓の外に立てた背景ボード (景色の画像を発光気味に貼った)', True, '見えている (窓越しの景色)', A_img('outside_view.png'))

    # ================= 壁の飾り =================
    def poster(name, matk, img, loc, rot, size, tech):
        bm = bmesh.new()
        bm_box(bm, 0, 0, 0, size[0], 0.015, size[1])
        me = finalize(bm, name + '_mesh', uv=1.0, fits=[((0, -1, 0), None)])
        return reg(new_obj(name, me, C_deco, loc=loc, rot=rot, mats=[M[matk]]), tech, True, '見えているポスター', A_img(img))
    poster('Poster_Rules', 'poster_rules', 'poster_rules.png', (-2.55, 3.49, 1.5), (0, 0, 0), (0.8, 1.1), '薄い箱 + 前面だけフィットする UV')
    poster('Poster_Map', 'poster_map', 'poster_map.png', (4.49, 0.0, 1.7), deg(0, 0, -90), (2.0, 1.4), '右壁に回転して貼ったポスター')
    poster('Poster_Art1', 'poster_art1', 'poster_art1.png', (4.49, -1.8, 1.6), deg(0, 0, -90), (0.9, 0.9), '右壁のポスター')
    poster('Poster_Art2', 'poster_art2', 'poster_art2.png', (-1.0, -3.49, 1.8), deg(0, 0, 180), (0.7, 1.0), '奥壁のポスター')
    bm = bmesh.new()
    bm_box(bm, 0, 0, 0, 1.6, 0.03, 0.9)
    me = finalize(bm, 'Bulletin_Board_mesh', uv=1.0, fits=[((0, -1, 0), None)])
    reg(new_obj('Bulletin_Board', me, C_deco, loc=(2.2, -3.48, 1.5), rot=deg(0, 0, 180), mats=[M['cork']]),
        'コルク掲示板 (UV あり)', True, '見えている掲示板', A_img('cork.png'))
    # 時計 (親子 3 階層)
    bm = bmesh.new()
    bm_cyl(bm, 0, 0, 0, 0.22, 0.04, 32, axis='Y')
    me = finalize(bm, 'Clock_Body_mesh')
    clock = new_obj('Clock_Body', me, C_deco, loc=(3.6, 3.47, 2.55), mats=[M['clock_body']])
    reg(clock, '壁掛け時計の本体。円柱 (向きは Y 軸)。文字盤・針の親', True, '見えている時計', A_col((0.08, 0.08, 0.1)))
    bm = bmesh.new()
    res = bmesh.ops.create_circle(bm, cap_ends=True, cap_tris=False, segments=40, radius=0.2, calc_uvs=False)
    bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Matrix.Rotation(math.pi / 2, 3, 'X'), verts=res['verts'])
    me = finalize(bm, 'Clock_Face_mesh', fits=[((0, -1, 0), None)])
    face = new_obj('Clock_Face', me, C_deco, loc=(0, -0.0215, 0), parent=clock, mats=[M['clock_face']])
    reg(face, '文字盤。円形のポリゴン 1 枚 + 画像 (時計本体の子)', True, '見えている文字盤', A_img('clock_face.png'))
    me = mesh_boxes('Clock_Hand_H_mesh', [(0, 0, 0.045, 0.014, 0.003, 0.09)])
    h1 = new_obj('Clock_Hand_H', me, C_deco, loc=(0, -0.004, 0), rot=deg(0, -40, 0), parent=face, mats=[M['clock_hand']])
    reg(h1, '短針。文字盤の子 (孫) で回転つき', True, '見えている針', A_col((0.05, 0.05, 0.05)))
    me = mesh_boxes('Clock_Hand_M_mesh', [(0, 0, 0.065, 0.01, 0.003, 0.13)])
    h2 = new_obj('Clock_Hand_M', me, C_deco, loc=(0, -0.006, 0), rot=deg(0, 120, 0), parent=face, mats=[M['clock_hand']])
    reg(h2, '長針。文字盤の子 (孫) で回転つき', True, '見えている針', A_col((0.05, 0.05, 0.05)))
    # 壁のディスプレイ (発光)
    me = mesh_boxes('Display_Frame_mesh', [(0, 0, 0, 0.9, 0.05, 0.55)])
    dframe = new_obj('Wall_Display_Frame', me, C_deco, loc=(2.55, 3.475, 1.55), mats=[M['disp_frame']])
    reg(dframe, '壁掛けディスプレイの枠', True, '見えている', A_col((0.04, 0.04, 0.05)))
    me = mesh_boxes('Display_Screen_mesh', [(0, 0, 0, 0.84, 0.008, 0.49)])
    dscreen = new_obj('Wall_Display_Screen', me, C_deco, loc=(0, -0.027, 0), parent=dframe, mats=[M['disp_screen']])
    reg(dscreen, '発光する画面。Emission シェーダーを直接つないだ材質 (強さ 3)。枠の子', True, '見えている発光面',
        A_emis((0.2, 0.65, 1.0)))

    # ================= 生徒の机と椅子 =================
    desk_top_mesh = mesh_boxes('Desk_Top_shared_mesh', [(0, 0, 0.7175, 0.6, 0.45, 0.035)], uv=0.6)
    frame_parts = [(-0.27, -0.19, 0.35, 0.03, 0.03, 0.7), (0.27, -0.19, 0.35, 0.03, 0.03, 0.7),
                   (-0.27, 0.19, 0.35, 0.03, 0.03, 0.7), (0.27, 0.19, 0.35, 0.03, 0.03, 0.7),
                   (0, 0.0, 0.45, 0.5, 0.36, 0.012), (0, 0.19, 0.6, 0.54, 0.02, 0.03)]
    desk_frame_mesh = mesh_boxes('Desk_Frame_shared_mesh', frame_parts, uv=0.5)
    cols = {'A': -2.4, 'B': -0.7, 'C': 1.0}
    rows = {1: -2.0, 2: -0.4, 3: 1.2}
    rr = random.Random(5)
    for cn, cx in cols.items():
        for rn, ry in rows.items():
            rz = math.radians(rr.uniform(-3, 3))
            lx, ly = cx + rr.uniform(-0.04, 0.04), ry + rr.uniform(-0.04, 0.04)
            t = new_obj('Desk_%s%d_Top' % (cn, rn), desk_top_mesh, C_furn, loc=(lx, ly, 0), rot=(0, 0, rz), mats=[M['desk_top']])
            reg(t, '机の天板。メッシュを 9 台で共有 (リンク複製)・UV あり', True, '見えている天板', A_img('desk_top.png'),
                shared_mesh='Desk_Top_shared_mesh')
            f = new_obj('Desk_%s%d_Frame' % (cn, rn), desk_frame_mesh, C_furn, loc=(lx, ly, 0), rot=(0, 0, rz), mats=[M['desk_frame']])
            reg(f, '机の脚と棚。メッシュを 9 台で共有 (リンク複製)', True, '見えている脚', A_col((0.55, 0.57, 0.6)),
                shared_mesh='Desk_Frame_shared_mesh')
    # 椅子: 配列モディファイア (オブジェクトオフセット) で 3 脚ずつ並べる
    chair_parts = [(0, 0, 0.43, 0.38, 0.38, 0.04, 0), (0, -0.18, 0.7, 0.38, 0.03, 0.3, 0),
                   (-0.17, -0.17, 0.2, 0.03, 0.03, 0.4, 1), (0.17, -0.17, 0.2, 0.03, 0.03, 0.4, 1),
                   (-0.17, 0.17, 0.2, 0.03, 0.03, 0.4, 1), (0.17, 0.17, 0.2, 0.03, 0.03, 0.4, 1)]
    chair_mesh = mesh_boxes('Chair_shared_mesh', chair_parts, uv=0.4)
    for cn, cx in cols.items():
        ch = new_obj('Chair_Col_%s' % cn, chair_mesh, C_furn, loc=(cx, rows[1] - 0.52, 0), mats=[M['chair_seat'], M['chair_leg']])
        off = new_empty('Chair_Offset_%s' % cn, C_help, loc=(0, 1.6, 0), rot=deg(0, 0, 3 if cn == 'C' else 0), parent=ch,
                        size=0.2, disp='ARROWS')
        md = ch.modifiers.new('Array', 'ARRAY')
        md.count = 3
        md.use_relative_offset = False
        md.use_constant_offset = False
        md.use_object_offset = True
        md.offset_object = off
        reg(ch, '1 脚のメッシュ + 配列モディファイア (オブジェクトオフセット=子の Empty) で前後 3 脚を並べた。座面は画像・脚は単色の 2 材質', True,
            '見えている椅子 3 脚分 (評価後のメッシュ)', A_img('chair_seat.png'), array_count=3, shared_mesh='Chair_shared_mesh')
        reg(off, '配列モディファイアのオフセット用 Empty (子)', False, '形を持たない補助の Empty')

    # ================= 先生の机まわり =================
    bm = bmesh.new()
    bm_box(bm, 0, 0, 0.74, 1.5, 0.7, 0.04)
    bm_box(bm, 0, -0.32, 0.45, 1.3, 0.02, 0.55)
    me = finalize(bm, 'Teacher_Desk_mesh', uv=0.8, smooth=True)
    td = new_obj('Teacher_Desk', me, C_furn, loc=(0.2, 2.3, 0), mats=[M['teacher_wood']])
    md = td.modifiers.new('Bevel', 'BEVEL')
    md.width = 0.012
    md.segments = 2
    md.limit_method = 'ANGLE'
    wn = td.modifiers.new('WeightedNormal', 'WEIGHTED_NORMAL')
    wn.keep_sharp = True
    wn.weight = 50
    if hasattr(me, 'use_auto_smooth'):
        me.use_auto_smooth = True
    reg(td, '天板 + 前板。ベベル + Weighted Normal モディファイアでカスタム分割法線 (エッジのハイライトを整える作り方)', True,
        '見えている先生の机 (ベベル後の形)', A_img('teacher_desk_wood.png'))
    ped_parts = [(0, 0, 0.35, 0.4, 0.6, 0.7), (0, -0.305, 0.58, 0.36, 0.01, 0.18, 1), (0, -0.305, 0.35, 0.36, 0.01, 0.18, 1),
                 (0, -0.305, 0.12, 0.36, 0.01, 0.18, 1), (-0.12, -0.315, 0.58, 0.03, 0.02, 0.03, 2),
                 (-0.12, -0.315, 0.35, 0.03, 0.02, 0.03, 2), (-0.12, -0.315, 0.12, 0.03, 0.02, 0.03, 2)]
    ped_mesh = mesh_boxes('Pedestal_shared_mesh', ped_parts, uv=0.6)
    pl = new_obj('Teacher_Pedestal_L', ped_mesh, C_furn, loc=(-0.35, 2.3, 0),
                 mats=[M['teacher_wood'], M['teacher_wood'], M['brass']])
    reg(pl, '引き出しユニット (左)。取っ手は左寄りの非対称', True, '見えている引き出し', A_img('teacher_desk_wood.png'),
        shared_mesh='Pedestal_shared_mesh')
    pr = new_obj('Teacher_Pedestal_R', ped_mesh, C_furn, loc=(0.75, 2.3, 0), scale=(-1, 1, 1))
    reg(pr, '左のユニットを X 方向に -1 倍の負のスケールで鏡写しにした複製 (メッシュ共有)。取っ手は右寄りになる', True,
        '見えている引き出し (鏡写し・面の向きに注意)', A_img('teacher_desk_wood.png'), shared_mesh='Pedestal_shared_mesh')
    tc_parts = [(0, 0, 0.5, 0.5, 0.5, 0.06, 0), (0, 0.23, 0.8, 0.5, 0.05, 0.5, 0), (0, 0, 0.25, 0.06, 0.06, 0.45, 1),
                (0, 0, 0.03, 0.55, 0.06, 0.05, 1), (0, 0, 0.03, 0.06, 0.55, 0.05, 1)]
    me = mesh_boxes('Teacher_Chair_mesh', tc_parts, uv=0.5)
    reg(new_obj('Teacher_Chair', me, C_furn, loc=(0.2, 2.95, 0), rot=deg(0, 0, 165),
                mats=[M['tchair'], M['chair_leg']]), '先生の椅子。2 材質', True, '見えている', A_col((0.12, 0.12, 0.16)))
    me = mesh_boxes('PC_Monitor_mesh', [(0, 0, 0.18, 0.52, 0.035, 0.32), (0, 0.05, 0.015, 0.2, 0.15, 0.03), (0, 0.03, 0.08, 0.04, 0.04, 0.13)])
    mon = new_obj('Teacher_PC_Monitor', me, C_furn, loc=(0.2, 2.45, 0.76), rot=deg(0, 0, 185), mats=[M['monitor']])
    reg(mon, 'モニター本体。回転させた親 (画面の親)', True, '見えている', A_col((0.1, 0.1, 0.12)))
    me = mesh_boxes('PC_Screen_mesh', [(0, 0, 0, 0.48, 0.004, 0.28)])
    scr = new_obj('Teacher_PC_Screen', me, C_furn, loc=(0, -0.019, 0.19), parent=mon, mats=[M['pc_screen']])
    reg(scr, '発光する画面。Emission シェーダー。モニター (回転した親) の子', True, '見えている発光面', A_emis((0.85, 0.9, 1.0)))
    me = mesh_boxes('Keyboard_mesh', [(0, 0, 0.01, 0.42, 0.14, 0.02)])
    reg(new_obj('Teacher_Keyboard', me, C_furn, loc=(0.2, 2.2, 0.76), rot=deg(0, 0, -4), mats=[M['keyboard']]), 'キーボード', True,
        '見えている', A_col((0.7, 0.7, 0.72)))
    bm = bmesh.new()
    bm_box(bm, 0, 0, 0.005, 2.4, 1.6, 0.01)
    me = finalize(bm, 'Rug_mesh', uv=0.8, fits=[((0, 0, 1), None)])
    reg(new_obj('Rug_Teacher', me, C_furn, loc=(0.2, 2.2, 0), rot=deg(0, 0, 4), mats=[M['carpet']]),
        'ラグ。厚み 1cm の箱 + 上面に画像 (UV あり)', True, '見えているラグ', A_img('carpet.png'))

    # ================= 棚 (鏡写し = 負のスケール) =================
    cab_parts = [(0, 0, 0.9, 0.7, 0.4, 1.8, 0), (0, -0.21, 0.92, 0.66, 0.02, 1.7, 1), (-0.25, -0.235, 0.95, 0.02, 0.03, 0.25, 2)]
    bm = bmesh.new()
    for p in cab_parts:
        bm_box(bm, *p[:6], mi=p[6])
    cab_mesh = finalize(bm, 'Cabinet_shared_mesh', uv=0.7, fits=[((0, -1, 0), 1)])
    ca = new_obj('Cabinet_A', cab_mesh, C_furn, loc=(-4.05, 3.3, 0), mats=[M['cab_body'], M['cab_door'], M['metal']])
    reg(ca, '戸棚。扉の絵 (黄色い三角) と取っ手が左寄りの非対称', True, '見えている戸棚', A_img('cabinet_front.png'),
        shared_mesh='Cabinet_shared_mesh')
    cb = new_obj('Cabinet_B', cab_mesh, C_furn, loc=(-3.35, 3.3, 0), scale=(-1, 1, 1))
    reg(cb, '戸棚 A を X 方向 -1 倍 (負のスケール) で鏡写しにした複製。メッシュ共有。絵も取っ手も右寄りに反転して見える', True,
        '見えている戸棚 (鏡写し・面の向きに注意)', A_img('cabinet_front.png'), shared_mesh='Cabinet_shared_mesh')
    # 収納棚 (親が負のスケールの階層)
    cub_frame_parts = [(0, 0, 0.015, 1.2, 0.35, 0.03), (0, 0, 0.785, 1.2, 0.35, 0.03), (-0.585, 0, 0.4, 0.03, 0.35, 0.8),
                       (0.585, 0, 0.4, 0.03, 0.35, 0.8), (-0.2, 0, 0.4, 0.02, 0.35, 0.8), (0.2, 0, 0.4, 0.02, 0.35, 0.8),
                       (0, -0.165, 0.4, 1.2, 0.02, 0.8)]
    cub_frame_mesh = mesh_boxes('Cubby_Frame_shared_mesh', cub_frame_parts, uv=0.5)
    bin_defs = [('bin_red', 'bin_red.png', -0.4), ('bin_green', 'bin_green.png', 0.0), ('bin_blue', 'bin_blue.png', 0.4)]
    bin_meshes = {}
    for key, img, _x in bin_defs:
        bin_meshes[key] = mesh_boxes('Cubby_%s_mesh' % key, [(0, 0, 0, 0.32, 0.28, 0.2)], uv=0.32)
    for side, yc, sc_ in (('A', -1.3, (1, 1, 1)), ('B', 1.3, (-1, 1, 1))):
        root = new_empty('Cubby_Root_%s' % side, C_hier, loc=(-4.325, yc, 0), rot=deg(0, 0, -90), scale=sc_, size=0.3)
        neg = (sc_[0] < 0)
        reg(root, '収納棚グループの親 Empty。' + ('X が -1 倍の負のスケールで鏡写し (子はそのまま)' if neg else '通常の向き'), False,
            '形を持たない親 Empty。子のメッシュは親の変形 (鏡写し含む) を受けた位置・向きで出るのが正しい')
        fr = new_obj('Cubby_Frame_%s' % side, cub_frame_mesh, C_hier, parent=root, mats=[M['cubby_frame']])
        reg(fr, '収納棚の枠。親 Empty の変形 (%s) を継承' % ('負のスケール' if neg else '通常'), True, '見えている枠', A_col((0.85, 0.78, 0.6)),
            shared_mesh='Cubby_Frame_shared_mesh')
        for key, img, bx in bin_defs:
            b = new_obj('Cubby_Bin_%s_%s' % (side, key.split('_')[1]), bin_meshes[key], C_hier, loc=(bx, 0.0, 0.13), parent=root,
                        mats=[M[key]])
            reg(b, '収納箱。親 Empty の変形 (%s) を継承。色の並びが鏡写しになる' % ('負のスケール' if neg else '通常'), True, '見えている箱',
                A_img(img), shared_mesh='Cubby_%s_mesh' % key)

    # ================= cm 単位でインポートしたロッカー (親 0.01 倍・子メッシュ 100 倍) =================
    lk_root = new_empty('Lockers_Import_Root', C_hier, loc=(4.1, 2.9, 0), rot=deg(0, 0, -90), scale=(0.01, 0.01, 0.01), size=30)
    reg(lk_root, 'FBX を cm 単位で読み込んだ想定の親 Empty (スケール 0.01)。子のメッシュは 100 倍の大きさで作ってある', False,
        '形を持たない親 Empty。子は 0.01 を掛けた実寸 (約 0.35m 幅) で出るのが正しい')
    bm = bmesh.new()
    bm_box(bm, 17.5, 20, 90, 35, 40, 180)
    lk_mesh = finalize(bm, 'Locker_cm_mesh', uv=100.0, fits=[((0, -1, 0), None)])
    for i in range(4):
        sc_ = (1, 1, 0.55) if i == 3 else (1, 1, 1)
        lk = new_obj('Locker_%d' % (i + 1), lk_mesh, C_hier, loc=(i * 36.0, 0, 0), scale=sc_, parent=lk_root, mats=[M['locker']])
        reg(lk, 'ロッカー。メッシュは cm 単位 (180 の高さ)・親が 0.01 倍' + ('・子自身も Z を 0.55 倍した低いロッカー' if i == 3 else ''), True,
            '見えているロッカー (実寸 1.8m、4 番だけ約 1.0m)', A_img('locker_blue.png'), shared_mesh='Locker_cm_mesh')

    # ================= 拡大率がバラバラの入れ子 (2 倍 → 0.5 倍 → 0.25 倍) =================
    tr = new_empty('Trophy_Shelf_Root', C_hier, loc=(4.0, 0.2, 0), rot=deg(0, 0, -90), scale=(2, 2, 2), size=0.3)
    reg(tr, 'トロフィー棚グループの親 Empty (スケール 2)', False, '形を持たない親 Empty')
    sh_parts = [(-0.45, 0, 0.65, 0.04, 0.3, 1.3), (0.45, 0, 0.65, 0.04, 0.3, 1.3), (0, 0, 0.025, 0.9, 0.3, 0.05),
                (0, 0, 0.65, 0.9, 0.3, 0.04), (0, 0, 1.28, 0.9, 0.3, 0.04), (0, 0.14, 0.65, 0.9, 0.02, 1.3)]
    me = mesh_boxes('Trophy_Shelf_mesh', sh_parts, uv=0.6)
    shelf = new_obj('Trophy_Shelf', me, C_hier, scale=(0.5, 0.5, 0.5), parent=tr, mats=[M['shelf_color']])
    reg(shelf, 'トロフィー棚。親が 2 倍・自分が 0.5 倍 (実寸は 1 倍)', True, '見えている棚 (実寸 約 0.9m 幅)', A_col((0.55, 0.4, 0.25)))
    bm = bmesh.new()
    bm_cyl(bm, 0, 0, 0.05, 0.22, 0.1, 16)
    bm_cyl(bm, 0, 0, 0.3, 0.05, 0.4, 12)
    bm_cyl(bm, 0, 0, 0.62, 0.2, 0.25, 16, r2=0.32)
    me = finalize(bm, 'Trophy_Cup_mesh', smooth=True)
    cup = new_obj('Trophy_Cup', me, C_hier, loc=(-0.2, 0, 0.69), scale=(0.25, 0.25, 0.25), parent=shelf, mats=[M['gold']])
    reg(cup, 'トロフィーのカップ。祖父 2 倍 × 親 0.5 倍 × 自分 0.25 倍 (メッシュは実寸の 4 倍で作ってある)', True, '見えている (実寸 約 0.18m)',
        A_col((0.9, 0.72, 0.15)))
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=0.4, calc_uvs=False)
    for f in bm.faces:
        f.smooth = True
    me = finalize(bm, 'Trophy_Ball_mesh')
    ball = new_obj('Trophy_Ball', me, C_hier, loc=(0.2, 0, 0.8), scale=(0.25, 0.25, 0.2), parent=shelf, mats=[M['ball']])
    reg(ball, 'ボール。入れ子の拡大率 (Z だけ 0.2 の不均一)', True, '見えている (扁平な球)', A_col((0.85, 0.12, 0.12)))

    # ================= 不均一な親 + 回転した子 (せん断が出る) =================
    lr = new_empty('Ladder_Root', C_hier, loc=(-3.9, -2.9, 0), scale=(1, 1, 1.4), size=0.3)
    reg(lr, '脚立の親 Empty。Z だけ 1.4 倍の不均一スケール', False, '形を持たない親 Empty')
    lp = [(-0.2, 0, 0.6, 0.04, 0.04, 1.2), (0.2, 0, 0.6, 0.04, 0.04, 1.2)]
    for k in range(5):
        lp.append((0, 0, 0.2 + k * 0.22, 0.4, 0.03, 0.03))
    me = mesh_boxes('Ladder_mesh', lp, uv=0.5)
    reg(new_obj('Step_Ladder', me, C_hier, rot=deg(-14, 0, 0), parent=lr, mats=[M['ladder']]),
        '脚立。不均一スケールの親の下で X 軸に 14 度傾けた子 (せん断になる配置)', True, '見えている脚立 (せん断を含む形)', A_col((0.85, 0.7, 0.15)))

    # ================= 重い石と台座 =================
    me = mesh_boxes('Pedestal_Marble_mesh', [(0, 0, 0.45, 0.4, 0.4, 0.9)], uv=0.4)
    reg(new_obj('Pedestal_Marble', me, C_props, loc=(2.6, 2.7, 0), mats=[M['marble']]), '大理石柄の台座 (UV あり)', True, '見えている台座',
        A_img('pedestal_marble.png'))
    me = mesh_sphere_rock('Rock_Sample_mesh', 520, 380)
    reg(new_obj('Display_Rock', me, C_props, loc=(2.6, 2.7, 1.11), scale=(0.24, 0.22, 0.2), mats=[M['stone']]),
        '約 20 万頂点の石 (UV 球 520x380 をノイズで変形)。UV 無し・ノイズで色を作る手続き型材質', True, '見えている石。頂点が多くても出る必要がある',
        A_proc((0.43, 0.385, 0.34)))

    # ================= 観葉植物 =================
    pot_bm = bmesh.new()
    bm_cyl(pot_bm, 0, 0, 0.11, 0.1, 0.22, 16, r2=0.13)
    pot_mesh = finalize(pot_bm, 'Plant_Pot_shared_mesh', smooth=True)
    leaf_mesh = mesh_plant('Plant_Leaves_shared_mesh', 0.7, 0.7)
    pot = new_obj('Plant_Teacher_Pot', pot_mesh, C_props, loc=(-1.9, 3.1, 0), mats=[M['pot']])
    reg(pot, '植木鉢。円錐台', True, '見えている鉢', A_col((0.75, 0.38, 0.22)), shared_mesh='Plant_Pot_shared_mesh')
    leaves = new_obj('Plant_Teacher_Leaves', leaf_mesh, C_props, loc=(0, 0, 0.22), parent=pot, mats=[M['leaf']])
    reg(leaves, '十字に交差させた板 3 枚 + 葉の形に抜いたアルファ画像 (アルファクリップ)。鉢の子', True,
        '見えている葉。透明部分は抜けるのが正しい', A_alpha('plant_leaf.png'), shared_mesh='Plant_Leaves_shared_mesh')
    sp = new_obj('Plant_SRC_Pot', pot_mesh, C_src, mats=[M['pot']])
    reg(sp, 'コレクションインスタンスの元 (除外コレクション SRC_Plant の中)', False,
        '元のコレクションはビューレイヤーから除外してあるので、元オブジェクト自体は出ない。並べた Empty 側が出る', A_col((0.75, 0.38, 0.22)))
    sl = new_obj('Plant_SRC_Leaves', leaf_mesh, C_src, loc=(0, 0, 0.22), mats=[M['leaf']])
    reg(sl, 'コレクションインスタンスの元 (除外コレクションの中)', False, '除外コレクション内の元オブジェクト自体は出ない (並べた Empty 側が出る)', A_alpha('plant_leaf.png'))
    for nm, loc, rz in (('Plant_Inst_A', (-4.2, -1.3, 0.8), 20), ('Plant_Inst_B', (-4.2, 1.3, 0.8), 140)):
        e = new_empty(nm, C_props, loc=loc, rot=deg(0, 0, rz), size=0.2)
        e.instance_type = 'COLLECTION'
        e.instance_collection = C_src
        reg(e, 'コレクションインスタンス (ローカルのコレクション SRC_Plant)。収納棚の上に 1 つずつ置いた', True,
            '並べた元。鉢と葉の 2 オブジェクト分が見える', A_alpha('plant_leaf.png'), instances=1, instance_source='SRC_Plant (local, excluded)')

    # ================= 備品など =================
    for i, (x, y) in enumerate([(-1.5, -1.5), (-1.5, 0.5), (-1.5, 2.3), (1.5, -1.5), (1.5, 0.5), (1.5, 2.3)], start=1):
        me = mesh_boxes('Ceiling_Light_%d_mesh' % i, [(0, 0, 0, 1.2, 0.4, 0.03)])
        reg(new_obj('Ceiling_Light_%d' % i, me, C_props, loc=(x, y, 2.985), mats=[M['light_panel']]),
            '天井の照明パネル。Principled の Emission (強さ 8)', True, '見えている発光パネル', A_emis((1.0, 0.98, 0.9)))
    me = mesh_boxes('Projector_mesh', [(0, 0, 0, 0.3, 0.25, 0.1)])
    reg(new_obj('Projector_Body', me, C_props, loc=(-0.1, -0.4, 2.62), mats=[M['projector']]), 'プロジェクター', True, '見えている', A_col((0.9, 0.9, 0.92)))
    cd = bpy.data.curves.new('Projector_Cable_curve', 'CURVE')
    cd.dimensions = '3D'
    cd.bevel_depth = 0.012
    cd.bevel_resolution = 2
    cd.resolution_u = 12
    sp_ = cd.splines.new('BEZIER')
    sp_.bezier_points.add(2)
    for pnt, co in zip(sp_.bezier_points, [(-0.1, -0.4, 2.67), (0.2, 0.3, 2.78), (0.5, 1.0, 2.99)]):
        pnt.co = co
        pnt.handle_left_type = 'AUTO'
        pnt.handle_right_type = 'AUTO'
    cd.materials.append(M['cable'])
    reg(new_obj('Projector_Cable', cd, C_props), 'ベジェ曲線 (CURVE) にベベル深度 1.2cm で太さを付けたケーブル', True,
        '見えているケーブル (曲線を面にしたもの)', A_col((0.03, 0.03, 0.03)))
    bm = bmesh.new()
    bm_cyl(bm, 0, 0, 0.175, 0.14, 0.35, 32, r2=0.12)
    me = finalize(bm, 'Trash_Can_mesh', smooth=True)
    tcn = new_obj('Trash_Can', me, C_props, loc=(1.8, 3.2, 0), mats=[M['trash']])
    wn = tcn.modifiers.new('WeightedNormal', 'WEIGHTED_NORMAL')
    wn.keep_sharp = True
    if hasattr(me, 'use_auto_smooth'):
        me.use_auto_smooth = True
    reg(tcn, 'なめらか表示の円錐台 + Weighted Normal モディファイアのみ (縁の分割法線を整える)', True, '見えているゴミ箱', A_col((0.15, 0.4, 0.25)))
    me = mesh_boxes('Planter_Brick_mesh', [(0, 0, 0.2, 0.6, 0.3, 0.4)])
    reg(new_obj('Planter_Brick', me, C_props, loc=(-2.6, 3.25, 0), mats=[M['brick']]),
        'UV 無し。レンガテクスチャ (ノード) を Object 座標で貼った手続き型', True, '見えているプランター', A_proc((0.6, 0.25, 0.18)))

    # ================= リンクしたコレクション (別 .blend) =================
    with bpy.data.libraries.load(LIB_BLEND, link=True, relative=True) as (df, dt):
        dt.collections = [c for c in df.collections if c == 'LIB_Bookshelf']
    lib_coll = dt.collections[0]
    for nm, loc, rz, sc_ in (('Shelf_Link_A', (3.4, -3.33, 0), 180, (1, 1, 1)), ('Shelf_Link_B', (-3.4, -3.33, 0), 180, (-1, 1, 1))):
        e = new_empty(nm, C_link, loc=loc, rot=deg(0, 0, rz), scale=sc_, size=0.3)
        e.instance_type = 'COLLECTION'
        e.instance_collection = lib_coll
        neg = sc_[0] < 0
        reg(e, '別の .blend (library_shelf.blend) からリンクしたコレクション LIB_Bookshelf のインスタンス Empty' +
            ('。X を -1 倍した鏡写し' if neg else ''), True,
            'リンクした本棚 (棚板 + 本 12 冊)。リンク先の画像は外部ファイル (textures/)', A_img('shelf_wood.png'), instances=1,
            instance_source='library_shelf.blend::LIB_Bookshelf', collection_object_count=len(lib_coll.objects))

    # ================= 下書き・補助 (出ないのが正しいもの) =================
    me = mesh_boxes('Draft_Chair_Old_mesh', [(0, 0, 0.25, 0.4, 0.4, 0.5)])
    dco = new_obj('Draft_Chair_Old', me, C_help, loc=(-2.4, -1.2, 0), mats=[M['draft_red']])
    dco.hide_set(True)
    reg(dco, '作りかけの下書きの椅子。目のアイコンで隠してある', False, '目のアイコンで隠した下書き → 出ないのが正しい', A_col((0.8, 0.2, 0.2)))
    me = mesh_boxes('Old_Desk_mesh', [(0, 0, 0.36, 0.6, 0.45, 0.72)])
    odm = new_obj('Old_Desk_Mesh', me, C_help, loc=(3.0, -1.0, 0), mats=[M['draft_gray']])
    odm.hide_viewport = True
    reg(odm, '古い版の机。モニターのアイコン (ビューポートで無効) で隠してある', False, 'ビューポート無効で隠した古い版 → 出ないのが正しい',
        A_col((0.5, 0.5, 0.5)))
    me = mesh_boxes('Collision_Hull_mesh', [(0, 0, 0.9, 0.7, 0.4, 1.8)])
    ch = new_obj('Collision_Hull', me, C_help, loc=(-4.05, 3.3, 0), mats=[M['draft_gray']])
    ch.display_type = 'WIRE'
    ch.hide_render = True
    reg(ch, '戸棚の当たり判定用ボックス。表示はワイヤー・レンダー無効', False, 'レンダー無効のワイヤー表示の補助物 → 出ないのが正しい',
        A_col((0.5, 0.5, 0.5)))
    bm = bmesh.new()
    bm_box(bm, 0, 0, 0.004, 9.0, 7.0, 0.002)
    me = finalize(bm, 'Layout_Guide_mesh')
    lg = new_obj('Layout_Guide_Plane', me, C_help, mats=[M['guide']])
    lg.hide_render = True
    reg(lg, '配置の目安にした床の板。ビューポートでは見えるがレンダー無効', False, 'レンダー無効の補助物 → 出ないのが正しい', A_col((0.4, 0.4, 0.45)))
    me = mesh_boxes('Draft_Sofa_mesh', [(0, 0, 0.2, 1.8, 0.8, 0.4), (0, 0.35, 0.55, 1.8, 0.15, 0.4)])
    ds = new_obj('Draft_Sofa', me, C_wip, loc=(2.0, -2.8, 0), mats=[M['draft_red']])
    reg(ds, '未採用の下書きソファ。コレクション WIP_Drafts ごと目のアイコンで隠してある', False,
        'コレクションごと隠した下書き → 出ないのが正しい', A_col((0.8, 0.2, 0.2)))
    me = mesh_boxes('Draft_Sofa_Cushion_mesh', [(0, 0, 0.45, 0.5, 0.5, 0.1)])
    dsc = new_obj('Draft_Sofa_Cushion', me, C_wip, loc=(2.0, -2.8, 0.1), mats=[M['draft_gray']])
    reg(dsc, '下書きソファのクッション (同じ隠しコレクション)', False, 'コレクションごと隠した下書き → 出ないのが正しい', A_col((0.5, 0.5, 0.5)))

    # ================= ライトとカメラ =================
    def add_light(name, ltype, energy, loc, rot=(0, 0, 0), size=None):
        ld = bpy.data.lights.new(name, ltype)
        ld.energy = energy
        if ltype == 'AREA':
            ld.shape = 'RECTANGLE'
            ld.size, ld.size_y = size
        if ltype == 'SUN':
            ld.angle = math.radians(3)
        o = new_obj(name, ld, C_light, loc=loc, rot=rot)
        reg(o, ltype + ' ライト', False, 'ライトは形を持たない')
        return o
    add_light('Area_Light_1', 'AREA', 350, (-1.5, -1.0, 2.9), size=(3, 2))
    add_light('Area_Light_2', 'AREA', 350, (1.5, 0.5, 2.9), size=(3, 2))
    add_light('Area_Light_3', 'AREA', 250, (-0.5, 2.4, 2.9), size=(3, 2))
    add_light('Sun_Outside', 'SUN', 3.0, (-8, 0, 8), rot=(0, math.radians(-55), math.radians(20)))

    def add_cam(name, loc, target, lens):
        cdat = bpy.data.cameras.new(name)
        cdat.lens = lens
        cdat.clip_start = 0.05
        cdat.clip_end = 200
        o = new_obj(name, cdat, C_light, loc=loc)
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        reg(o, 'カメラ', False, 'カメラは形を持たない')
        return o
    cam = add_cam('Camera_Main', (3.4, -3.2, 1.65), (-0.8, 2.4, 1.2), 18)
    add_cam('Camera_Alt', (-3.6, 3.0, 1.7), (1.5, -3.0, 1.1), 18)

    # ---- ワールド・レンダー設定 ----
    w = bpy.data.worlds.new('World')
    sc.world = w
    try:
        if hasattr(w, "use_nodes"): w.use_nodes = True   # 6.0 で属性ごと削除予定
    except Exception:
        pass
    if w.node_tree is not None:
        bg = w.node_tree.nodes.get('Background')
        if bg:
            bg.inputs[0].default_value = (*lin((0.62, 0.75, 1.0)), 1)
            bg.inputs[1].default_value = 0.8
    ids = [i.identifier for i in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items]
    sc.render.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in ids else ('BLENDER_EEVEE' if 'BLENDER_EEVEE' in ids else ids[0])
    sc.render.resolution_x = 960
    sc.render.resolution_y = 540
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'PNG'
    try:
        sc.eevee.taa_render_samples = 24
    except Exception:
        pass
    sc.view_settings.view_transform = 'Standard'
    sc.camera = cam

    # ---- コレクションの除外・非表示 ----
    lcs = bpy.context.view_layer.layer_collection.children
    lcs['SRC_Plant'].exclude = True
    lcs['WIP_Drafts'].hide_viewport = True
    bpy.context.view_layer.update()

    write_manifest(sc, lib_coll)
    bpy.ops.wm.save_as_mainfile(filepath=ROOM_BLEND, compress=False)

    if DO_RENDER:
        # Blender の目のアイコン(H)は表示だけの切り替えで、レンダーには写ってしまう。
        # render.png は should_export=false の物 (下書き等) を除いて撮る。保存済みの room.blend には影響しない。
        for r in ROWS.values():
            if (not r['should_export']) and r['obj'].type in ('MESH', 'CURVE', 'FONT') and r['obj'].name in bpy.context.view_layer.objects:
                r['obj'].hide_render = True
        bpy.data.collections['WIP_Drafts'].hide_render = True
        sc.render.filepath = os.path.join(OUT, 'render.png')
        bpy.ops.render.render(write_still=True)
        print('RENDERED', sc.render.filepath)


# --------------------------------------------------------------------------
# マニフェスト
# --------------------------------------------------------------------------
def manual_world(o):
    if o.parent is not None:
        return manual_world(o.parent) @ o.matrix_parent_inverse @ o.matrix_basis
    return o.matrix_basis.copy()


def bbox_center_and_count(o, dg):
    """(世界座標のバウンディングボックス中心, 評価後の頂点数) を返す。"""
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    count = 0

    def acc(corners):
        nonlocal mn, mx
        for c in corners:
            for k in range(3):
                mn[k] = min(mn[k], c[k])
                mx[k] = max(mx[k], c[k])

    def vcount(oe):
        try:
            me = oe.to_mesh()
            n = len(me.vertices)
            oe.to_mesh_clear()
            return n
        except Exception:
            return 0

    if o.type == 'EMPTY' and o.instance_type == 'COLLECTION' and o.instance_collection is not None:
        for inst in dg.object_instances:
            if inst.is_instance and inst.parent is not None and inst.parent.original.name == o.name:
                oe = inst.object
                if oe.type in ('MESH', 'CURVE', 'FONT', 'SURFACE'):
                    mw = inst.matrix_world
                    acc([mw @ Vector(c) for c in oe.bound_box])
                    count += vcount(oe)
        if count == 0:
            return list(o.matrix_world.translation), 0
    elif o.type in ('MESH', 'CURVE', 'FONT', 'SURFACE'):
        try:
            oe = o.evaluated_get(dg)
            mw = oe.matrix_world.copy()
            acc([mw @ Vector(c) for c in oe.bound_box])
            count = vcount(oe)
        except Exception:
            mw = manual_world(o)
            acc([mw @ Vector(c) for c in o.bound_box])
            count = len(o.data.vertices) if o.type == 'MESH' else 0
        # 除外コレクション内などで評価されていないと matrix_world が未計算 → 手計算で補う
        if mn.x > 1e8:
            mw = manual_world(o)
            acc([mw @ Vector(c) for c in o.bound_box])
    else:
        try:
            return list(o.matrix_world.translation), 0
        except Exception:
            return list(manual_world(o).translation), 0
    c = (mn + mx) / 2
    return [round(c.x, 4), round(c.y, 4), round(c.z, 4)], int(count)


def write_manifest(sc, lib_coll):
    view_layer = bpy.context.view_layer
    view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    # 登録漏れチェック (リンクされた外部オブジェクトは別扱い)
    local = [o for o in bpy.data.objects if o.library is None]
    missing = [o.name for o in local if o.name not in ROWS]
    assert not missing, 'manifest 未登録: %s' % missing
    objs = []
    total_v = 0
    for o in sorted(local, key=lambda x: x.name):
        r = ROWS[o.name]
        # 除外コレクションにある物は matrix_world が未評価なので手計算
        in_view = False
        try:
            in_view = o.name in view_layer.objects
        except Exception:
            pass
        if in_view:
            center, cnt = bbox_center_and_count(o, dg)
        else:
            mw = manual_world(o)
            mn = Vector((1e9, 1e9, 1e9))
            mx = Vector((-1e9, -1e9, -1e9))
            if o.type == 'MESH':
                for c in o.bound_box:
                    wv = mw @ Vector(c)
                    for k in range(3):
                        mn[k] = min(mn[k], wv[k])
                        mx[k] = max(mx[k], wv[k])
                cen = (mn + mx) / 2
                center = [round(cen.x, 4), round(cen.y, 4), round(cen.z, 4)]
                cnt = len(o.data.vertices)
            else:
                center = [round(x, 4) for x in mw.translation]
                cnt = 0
        vis = {
            'hide_get': bool(o.hide_get()) if in_view else None,
            'hide_viewport': bool(o.hide_viewport),
            'hide_render': bool(o.hide_render),
            'in_view_layer': bool(in_view),
            'visible_get': bool(o.visible_get()) if in_view else False,
            'display_type': o.display_type,
        }
        mats = [s.material.name for s in o.material_slots if s.material] if hasattr(o, 'material_slots') else []
        try:
            neg = bool(manual_world(o).determinant() < 0) if not in_view else bool(o.matrix_world.determinant() < 0)
        except Exception:
            neg = False
        has_uv = None
        if o.type == 'MESH':
            has_uv = len(o.data.uv_layers) > 0
        row = {
            'name': o.name, 'type': o.type, 'technique': r['technique'],
            'should_export': r['should_export'], 'why': r['why'],
            'appearance': r['appearance'],
            'world_bbox_center': center, 'approx_vertex_count': cnt,
            'materials': mats, 'visibility': vis,
            'parent': o.parent.name if o.parent else None,
            'parent_type': o.parent_type if o.parent else None,
            'has_uv': has_uv, 'negative_world_scale': neg,
        }
        row.update(r['extra'])
        if 'has_uv_expected' in row:
            assert row.pop('has_uv_expected') == has_uv
        if r['should_export']:
            total_v += cnt
        objs.append(row)
    notes = [
        'rgb は sRGB の 0〜1 (制作者がカラーピッカーで選んだ見た目の色)。ノードの内部値(線形)ではない。dominant_rgb は手続き型材質の「だいたいの色」',
        '画像 %d 枚は room.blend にパック済み。元ファイルの場所 (//textures/<名前>) には存在しない。同じ絵は reference_textures/ に答え合わせ用として置いてある' % len(IMG),
        'リンク元 library_shelf.blend の画像 (shelf_wood / book_*.png) は外部ファイルで textures/ にある (パックしていない)。リンクしたコレクションの中身は room のシーンに直接は入っていない (Empty のインスタンスでだけ見える)ので、リンク元のオブジェクトは行に出していない',
        'コレクションインスタンスの Empty の instances は 1 (Empty 1 個 = 1 インスタンス)。approx_vertex_count / world_bbox_center は展開後の中身の値。集合の中身の数は collection_object_count',
        '配列モディファイアの椅子 (Chair_Col_*) は実際のジオメトリで 3 脚分に増えるので instances ではなく array_count に書いた。approx_vertex_count は評価後 (3 脚分)',
        'world_bbox_center と approx_vertex_count はモディファイア・シェイプキー・ボーンポーズ適用後 (評価後) の値',
        'Door_Panel はアーマチュア Door_Rig のボーンにポーズで約 72 度開いた姿勢。Door_Rig 自体 (アーマチュア) は面を持たないので should_export=false',
        '標準フォントは日本語を持たないので黒板の文字は英数字のみ (Board_Text)',
        '制作者がよくやること: Alt+D 相当のリンク複製 (メッシュ共有)、負のスケールでの鏡写し、cm 単位で読み込んだ階層 (親 0.01 倍・子 100 倍)、'
        '不均一スケールの親の下に回転した子を置く、窓の開口を箱の組み合わせで作る、下書きを目のアイコン/コレクションの目で隠す',
        'Layout_Guide_Plane はビューポートでは見えるが hide_render=True。Collision_Hull は表示がワイヤーで hide_render=True。どちらも should_export=false',
        'Blender の目のアイコン (H) で隠した物は、レンダーには写る (表示だけの切り替え)。render.png は should_export=false の物を除いて撮っている。room.blend 自体は隠した状態のまま',
        '壁 3 枚 (Wall_Back / Wall_Front / Wall_Left) と Display_Rock・Planter_Brick には UV が無い。壁は Box 投影 (Object と Generated)、石とレンガは手続き型材質',
    ]
    mm = bpy.data.materials
    rb = {n: [getattr(mm[n], 'blend_method', None), getattr(mm[n], 'surface_render_method', None)]
          for n in ('Curtain_Lace_AlphaClip', 'Plant_Leaf_AlphaClip', 'Window_Glass', 'Door_Glass') if n in mm}
    eng = 'BLENDER_EEVEE' if BV >= (5, 0, 0) else 'BLENDER_EEVEE_NEXT'
    notes.append('Blender %s: レンダーエンジン ID は %s。Material.use_nodes は 5.x で非推奨警告が出るが使える。'
                 'アルファクリップは blend_method=CLIP を指定し画像のアルファを BSDF に直結したが、4.2・5.2 とも読み戻すと CLIP は HASHED(+DITHERED) に置き換わる。'
                 '窓ガラスは blend_method=BLEND + surface_render_method=BLENDED (4.2 だけ shadow_method=NONE も設定)' % (VER, eng))
    notes.append('材質の表示設定を作成後に読み戻した値 [blend_method, surface_render_method]: %s' % json.dumps(rb))
    man = {
        'stage': 'classroom', 'title': '教室 (黒板・窓・机と椅子・リンク本棚つき)',
        'blender_version': VER, 'objects': objs, 'notes': notes,
        'summary': {
            'object_count': len(objs),
            'exported_objects': sum(1 for x in objs if x['should_export']),
            'approx_vertices_exported': total_v,
            'packed_images': len(IMG),
            'materials': len(bpy.data.materials),
        },
    }
    with open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    print('MANIFEST objects=%d exported=%d verts(exported)=%d images=%d materials=%d' % (
        len(objs), man['summary']['exported_objects'], total_v, len(IMG), len(bpy.data.materials)))


# --------------------------------------------------------------------------
def main():
    if LIB_ONLY:
        build_library()
        return
    # リンク元を別プロセスで先に作る (同じスクリプト・同じ Blender)
    cmd = [bpy.app.binary_path, '-b', '--factory-startup', '-P', os.path.abspath(__file__), '--', OUT, '--lib']
    r = subprocess.run(cmd, env=os.environ.copy(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0 or not os.path.exists(LIB_BLEND):
        print(r.stdout[-3000:])
        raise RuntimeError('library build failed')
    build_room()


main()
