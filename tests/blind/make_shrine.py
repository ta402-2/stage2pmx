# -*- coding: utf-8 -*-
"""
make_shrine.py  --  和風・屋外ステージ(神社の境内・夜祭り)を「制作者が普通にやる作り方」で作る。

使い方:
  <Blender> -b --factory-startup -P make_shrine.py -- <出力フォルダ>

出力:
  <出力フォルダ>/shrine.blend        本体
  <出力フォルダ>/lib_komainu.blend   リンク元ライブラリ(狛犬コレクション)
  <出力フォルダ>/textures/*.png      スクリプト内で生成した画像
  <出力フォルダ>/manifest.json       何をどう作ったか(正解表)

Blender 4.2 LTS / 5.x の両方で動く(API 差は hasattr などで分岐し、分岐したら manifest の notes に書く)。
"""
import bpy
import bmesh
import json
import math
import os
import random
import sys

import numpy as np
from mathutils import Euler, Matrix, Vector

# ------------------------------------------------------------------ 引数
argv = sys.argv
OUT = os.path.abspath(argv[argv.index("--") + 1]) if "--" in argv else os.path.abspath("shrine_out")
TEXDIR = os.path.join(OUT, "textures")
os.makedirs(TEXDIR, exist_ok=True)
BLEND = os.path.join(OUT, "shrine.blend")
LIBBLEND = os.path.join(OUT, "lib_komainu.blend")
VERSION = bpy.app.version_string
NOTES = []          # manifest.notes
VER_NOTES = []      # 版ごとの分岐メモ(あとで notes に足す)
FALLBACKS = []      # 『この版では別のやり方に切り替えた』ものだけ入れる
rng = random.Random(20261016)


def vnote(msg, fallback=False):
    if msg not in VER_NOTES:
        VER_NOTES.append(msg)
    if fallback and msg not in FALLBACKS:
        FALLBACKS.append(msg)


# ------------------------------------------------------------------ 色ユーティリティ
def s2l(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def l2s(c):
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def lin(rgb):
    return [s2l(c) for c in rgb]


def mix_srgb(a, b, t=0.5):
    """sRGB 値 a,b を リニアで t 混ぜて sRGB に戻す(カラーランプの実際の補間と同じ)"""
    la, lb = lin(a), lin(b)
    return [round(l2s(x * (1 - t) + y * t), 3) for x, y in zip(la, lb)]


# ------------------------------------------------------------------ 初期化
def clear_all():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    for me in list(bpy.data.meshes):
        bpy.data.meshes.remove(me)
    for m in list(bpy.data.materials):
        bpy.data.materials.remove(m)
    for l in list(bpy.data.lights):
        bpy.data.lights.remove(l)
    for c in list(bpy.data.cameras):
        bpy.data.cameras.remove(c)
    for i in list(bpy.data.images):
        bpy.data.images.remove(i)


clear_all()
scene = bpy.context.scene
scene.name = "ShrineFestival"
view_layer = bpy.context.view_layer

# 先に一度保存して filepath を確定(相対パス・ライブラリのリンクに必要)
bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=False)

# ------------------------------------------------------------------ 画像(模様で区別できるようにスクリプトで生成)
IMAGES = {}   # 名前 -> 説明


def save_png(fname, arr, desc):
    """arr: HxWx3 or HxWx4 の float(0-1, sRGB 値)。上が画像の上。"""
    h, w = arr.shape[:2]
    if arr.shape[2] == 3:
        arr = np.concatenate([arr, np.ones((h, w, 1), np.float32)], axis=2)
    arr = np.clip(arr, 0, 1).astype(np.float32)[::-1]   # Blender のピクセルは下から
    img = bpy.data.images.new("tmp_" + fname, w, h, alpha=True)
    img.pixels.foreach_set(arr.ravel())
    path = os.path.join(TEXDIR, fname)
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    IMAGES[fname] = desc
    return path


def gen_textures():
    rs = np.random.RandomState(11)
    n = 256
    yy, xx = np.mgrid[0:n, 0:n]
    # 砂利: 砂紋(縦の細い筋)+粒+ひし形の目地
    base = np.array([0.66, 0.62, 0.55], np.float32)
    g = base[None, None, :] + (rs.rand(n, n, 1) - 0.5) * 0.16
    rake = 0.5 + 0.5 * np.sin(2 * np.pi * xx / 32.0)
    g *= (0.93 + 0.07 * rake)[..., None]
    g[rs.rand(n, n) > 0.985] *= 0.55
    dia = ((xx + yy) % 128 < 2) | ((xx - yy) % 128 < 2)
    g[dia] *= 0.78
    save_png("gravel.png", g, "砂利(砂紋の縦筋+黒い粒+ひし形の目地)")

    # 石畳: 2列x4段の石板、互い違い、色ムラ
    p = np.zeros((n, n, 3), np.float32)
    sw, sh = n // 2, n // 4
    for r in range(4):
        for c in range(2):
            col = np.array([0.52, 0.55, 0.60], np.float32) + (rs.rand(3) - 0.5) * 0.08
            x0 = (c * sw + (sw // 2 if r % 2 else 0)) % n
            for dx in range(sw):
                p[r * sh:(r + 1) * sh, (x0 + dx) % n] = col
    p += (rs.rand(n, n, 1) - 0.5) * 0.06
    for r in range(4):
        p[r * sh:r * sh + 3, :] = [0.18, 0.18, 0.20]
        for c in range(2):
            x0 = (c * sw + (sw // 2 if r % 2 else 0)) % n
            p[r * sh:(r + 1) * sh, x0:x0 + 3] = [0.18, 0.18, 0.20]
            if x0 + 3 > n:
                p[r * sh:(r + 1) * sh, 0:(x0 + 3) % n] = [0.18, 0.18, 0.20]
    save_png("paving.png", p, "石畳(2列x4段・互い違い・濃い目地)")

    # のれん: 藍地+白い円の家紋(中に赤い丸)
    nr = np.zeros((n, n, 3), np.float32)
    nr[:] = [0.10, 0.18, 0.42]
    nr[(xx // 32) % 2 == 1] = [0.14, 0.24, 0.52]
    d = np.hypot(xx - n / 2, yy - n / 2)
    nr[d < 82] = [0.96, 0.96, 0.94]
    nr[(d < 82) & (d > 70)] = [0.10, 0.18, 0.42]
    nr[d < 38] = [0.80, 0.12, 0.10]
    save_png("noren.png", nr, "のれん(藍の縦縞+白い丸の家紋+赤い丸)")

    # 日除け: 赤白の斜めストライプ
    aw = np.zeros((n, n, 3), np.float32)
    m = ((xx + yy) // 32) % 2 == 0
    aw[m] = [0.86, 0.14, 0.12]
    aw[~m] = [0.96, 0.95, 0.92]
    save_png("awning.png", aw, "屋台の日除け(赤白の斜めストライプ)")

    # 紅白幕: 横縞
    kh = np.zeros((128, 256, 3), np.float32)
    ky = np.mgrid[0:128, 0:256][0]
    kh[(ky // 32) % 2 == 0] = [0.82, 0.10, 0.12]
    kh[(ky // 32) % 2 == 1] = [0.97, 0.97, 0.96]
    kh[:4] = [0.85, 0.68, 0.20]
    kh[-4:] = [0.85, 0.68, 0.20]
    save_png("kouhaku.png", kh, "紅白幕(赤白の横縞+金の縁)")

    # 絵馬: 木地+斜線+赤い丸+濃い縁
    m128 = 128
    y2, x2 = np.mgrid[0:m128, 0:m128]
    em = np.zeros((m128, m128, 3), np.float32)
    em[:] = [0.76, 0.56, 0.34]
    em[((x2 + y2) % 16) < 2] *= 0.85
    dd = np.hypot(x2 - 64, y2 - 70)
    em[dd < 30] = [0.80, 0.10, 0.08]
    em[(dd < 12)] = [0.97, 0.95, 0.90]
    em[:6] = em[-6:] = [0.30, 0.18, 0.10]
    em[:, :6] = em[:, -6:] = [0.30, 0.18, 0.10]
    save_png("ema.png", em, "絵馬(木地+斜線+赤い丸+濃い縁)")

    # 葉(アルファ付き): 緑 / 紅葉
    def leaves(colors, seed, count):
        r2 = np.random.RandomState(seed)
        a = np.zeros((128, 128, 4), np.float32)
        yy2, xx2 = np.mgrid[0:128, 0:128].astype(np.float32)
        vv = 127 - yy2   # 上向きを正に
        for i in range(count):
            th = math.radians(-75 + 150 * i / max(1, count - 1) + r2.uniform(-6, 6))
            L = r2.uniform(46, 62)
            d = np.array([math.sin(th), math.cos(th)], np.float32)
            nvec = np.array([d[1], -d[0]], np.float32)
            base = np.array([64.0, 6.0], np.float32)
            c = base + d * L / 2
            px = xx2 - c[0]
            py = vv - c[1]
            u = (px * d[0] + py * d[1]) / (L / 2)
            v = (px * nvec[0] + py * nvec[1]) / (L / 5.5)
            inside = (u * u + v * v) <= 1.0
            col = np.array(colors[i % len(colors)], np.float32) * r2.uniform(0.85, 1.1)
            rib = np.abs(v) < 0.06
            a[inside, :3] = col
            a[inside & rib, :3] = col * 0.6
            a[inside, 3] = 1.0
        return a

    save_png("leaf_green.png", leaves([[0.18, 0.46, 0.14], [0.25, 0.55, 0.18], [0.14, 0.38, 0.12]], 3, 7),
             "木の葉(アルファ付き・緑の葉7枚の房)")
    save_png("leaf_maple.png", leaves([[0.80, 0.18, 0.08], [0.90, 0.42, 0.10], [0.70, 0.12, 0.10]], 5, 6),
             "紅葉(アルファ付き・赤橙の葉6枚の房)")

    # 参考図(Empty の参照画像): 方眼+円+四角
    pl = np.ones((256, 256, 3), np.float32) * 0.93
    y3, x3 = np.mgrid[0:256, 0:256]
    pl[(x3 % 32 == 0) | (y3 % 32 == 0)] = [0.70, 0.78, 0.90]
    pl[np.abs(np.hypot(x3 - 70, y3 - 170) - 40) < 2] = [0.1, 0.3, 0.7]
    pl[(np.abs(x3 - 150) < 50) & (np.abs(y3 - 60) < 30) & ((np.abs(x3 - 150) > 47) | (np.abs(y3 - 60) > 27))] = [0.7, 0.1, 0.1]
    save_png("reference_plan.png", pl, "参考用の配置図スケッチ(方眼+円+四角)")


gen_textures()


def load_image(fname):
    path = os.path.join(TEXDIR, fname)
    img = bpy.data.images.load(path, check_existing=True)
    img.filepath = bpy.path.relpath(path)
    img.name = fname
    return img


# ------------------------------------------------------------------ マテリアル
MAT_APP = {}   # マテリアル名 -> appearance dict


def new_mat(name):
    m = bpy.data.materials.new(name)
    try:
        if hasattr(m, "use_nodes"): m.use_nodes = True   # 6.0 で属性ごと削除予定
    except Exception:
        pass
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)
    return m, nt, out


def N(nt, kind, loc=(0, 0), **props):
    n = nt.nodes.new(kind)
    n.location = loc
    for k, v in props.items():
        setattr(n, k, v)
    return n


def principled(nt, base_srgb=None, rough=0.6, metallic=0.0, alpha=None):
    n = N(nt, "ShaderNodeBsdfPrincipled", (400, 0))
    if base_srgb is not None:
        n.inputs["Base Color"].default_value = (*lin(base_srgb), 1.0)
    n.inputs["Roughness"].default_value = rough
    n.inputs["Metallic"].default_value = metallic
    if alpha is not None:
        n.inputs["Alpha"].default_value = alpha
    return n


def set_blend(m, kind):
    """kind: 'HASHED' | 'BLEND' | 'OPAQUE'。版で名前が変わる/無くなるので hasattr で分岐"""
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = {"HASHED": "DITHERED", "BLEND": "BLENDED", "OPAQUE": "DITHERED"}[kind]
    elif hasattr(m, "blend_method"):
        m.blend_method = kind
        vnote("surface_render_method が無い版: blend_method で透過を設定", fallback=True)
    if hasattr(m, "blend_method") and not hasattr(m, "surface_render_method"):
        pass
    m.use_backface_culling = False


def mat_color(name, rgb, rough=0.6, metallic=0.0):
    m, nt, out = new_mat(name)
    p = principled(nt, rgb, rough, metallic)
    nt.links.new(p.outputs["BSDF"], out.inputs["Surface"])
    MAT_APP[name] = {"type": "color", "rgb": [round(c, 3) for c in rgb]}
    return m


def mat_emission(name, rgb, strength):
    m, nt, out = new_mat(name)
    e = N(nt, "ShaderNodeEmission", (400, 0))
    e.inputs["Color"].default_value = (*lin(rgb), 1.0)
    e.inputs["Strength"].default_value = strength
    nt.links.new(e.outputs["Emission"], out.inputs["Surface"])
    MAT_APP[name] = {"type": "emission", "rgb": [round(c, 3) for c in rgb]}
    return m


def mat_transparent(name, rgb, alpha, rough=0.05):
    m, nt, out = new_mat(name)
    p = principled(nt, rgb, rough, 0.0, alpha)
    nt.links.new(p.outputs["BSDF"], out.inputs["Surface"])
    set_blend(m, "BLEND")
    MAT_APP[name] = {"type": "transparent", "alpha": alpha, "rgb": [round(c, 3) for c in rgb]}
    return m


def mat_image(name, fname, tile=(1, 1), rough=0.85):
    m, nt, out = new_mat(name)
    tc = N(nt, "ShaderNodeTexCoord", (-700, 0))
    mp = N(nt, "ShaderNodeMapping", (-480, 0))
    mp.inputs["Scale"].default_value = (tile[0], tile[1], 1.0)
    im = N(nt, "ShaderNodeTexImage", (-250, 0))
    im.image = load_image(fname)
    im.extension = "REPEAT"
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], im.inputs["Vector"])
    p = principled(nt, None, rough)
    nt.links.new(im.outputs["Color"], p.inputs["Base Color"])
    nt.links.new(p.outputs["BSDF"], out.inputs["Surface"])
    MAT_APP[name] = {"type": "image", "image": fname}
    return m


def mat_alpha_image(name, fname):
    m, nt, out = new_mat(name)
    im = N(nt, "ShaderNodeTexImage", (-250, 0))
    im.image = load_image(fname)
    p = principled(nt, None, 0.7)
    nt.links.new(im.outputs["Color"], p.inputs["Base Color"])
    nt.links.new(im.outputs["Alpha"], p.inputs["Alpha"])
    nt.links.new(p.outputs["BSDF"], out.inputs["Surface"])
    set_blend(m, "HASHED")
    if hasattr(m, "shadow_method"):
        m.shadow_method = "HASHED"
    MAT_APP[name] = {"type": "alpha_image", "image": fname}
    return m


def mat_proc_wave(name, c0, c1, scale=4.0, direction="Z", rough=0.55, dist=5.0):
    """Wave テクスチャの木目 -> カラーランプ"""
    m, nt, out = new_mat(name)
    tc = N(nt, "ShaderNodeTexCoord", (-900, 0))
    mp = N(nt, "ShaderNodeMapping", (-700, 0))
    wv = N(nt, "ShaderNodeTexWave", (-480, 0), wave_type="BANDS", bands_direction=direction, wave_profile="SAW")
    wv.inputs["Scale"].default_value = scale
    wv.inputs["Distortion"].default_value = dist
    wv.inputs["Detail"].default_value = 3.0
    wv.inputs["Detail Scale"].default_value = 1.5
    ramp = N(nt, "ShaderNodeValToRGB", (-180, 0))
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (*lin(c0), 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (*lin(c1), 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wv.inputs["Vector"])
    nt.links.new(wv.outputs["Color"], ramp.inputs["Fac"])
    p = principled(nt, None, rough)
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    nt.links.new(p.outputs["BSDF"], out.inputs["Surface"])
    MAT_APP[name] = {"type": "procedural", "dominant_rgb": mix_srgb(c0, c1, 0.5)}
    return m


def mat_proc_stone(name, c0, c1, scale=5.0, rough=0.9):
    """Voronoi(距離) -> カラーランプ、Noise でバンプ"""
    m, nt, out = new_mat(name)
    tc = N(nt, "ShaderNodeTexCoord", (-900, 0))
    vo = N(nt, "ShaderNodeTexVoronoi", (-600, 120), voronoi_dimensions="3D", feature="F1")
    vo.inputs["Scale"].default_value = scale
    ns = N(nt, "ShaderNodeTexNoise", (-600, -160), noise_dimensions="3D")
    ns.inputs["Scale"].default_value = 40.0
    ns.inputs["Detail"].default_value = 6.0
    ramp = N(nt, "ShaderNodeValToRGB", (-300, 120))
    ramp.color_ramp.elements[0].position = 0.1
    ramp.color_ramp.elements[0].color = (*lin(c0), 1.0)
    ramp.color_ramp.elements[1].position = 0.9
    ramp.color_ramp.elements[1].color = (*lin(c1), 1.0)
    bump = N(nt, "ShaderNodeBump", (-100, -160))
    bump.inputs["Strength"].default_value = 0.25
    nt.links.new(tc.outputs["Object"], vo.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    nt.links.new(vo.outputs["Distance"], ramp.inputs["Fac"])
    nt.links.new(ns.outputs["Fac"], bump.inputs["Height"])
    p = principled(nt, None, rough)
    nt.links.new(ramp.outputs["Color"], p.inputs["Base Color"])
    nt.links.new(bump.outputs["Normal"], p.inputs["Normal"])
    nt.links.new(p.outputs["BSDF"], out.inputs["Surface"])
    MAT_APP[name] = {"type": "procedural", "dominant_rgb": mix_srgb(c0, c1, 0.5)}
    return m


def mat_proc_brick(name, c1, c2, mortar, scale=6.0):
    m, nt, out = new_mat(name)
    tc = N(nt, "ShaderNodeTexCoord", (-700, 0))
    br = N(nt, "ShaderNodeTexBrick", (-450, 0))
    br.inputs["Color1"].default_value = (*lin(c1), 1.0)
    br.inputs["Color2"].default_value = (*lin(c2), 1.0)
    br.inputs["Mortar"].default_value = (*lin(mortar), 1.0)
    br.inputs["Scale"].default_value = scale
    br.inputs["Mortar Size"].default_value = 0.02
    nt.links.new(tc.outputs["Object"], br.inputs["Vector"])
    p = principled(nt, None, 0.45, 0.0)
    nt.links.new(br.outputs["Color"], p.inputs["Base Color"])
    nt.links.new(p.outputs["BSDF"], out.inputs["Surface"])
    MAT_APP[name] = {"type": "procedural", "dominant_rgb": mix_srgb(c1, c2, 0.5)}
    return m


M = {}
M["gravel"] = mat_image("Gravel_Tiled", "gravel.png", tile=(33, 43), rough=0.95)
M["paving"] = mat_image("Sando_Paving", "paving.png", tile=(4, 28), rough=0.8)
M["torii_red"] = mat_proc_wave("Torii_Vermilion", (0.60, 0.09, 0.04), (0.88, 0.20, 0.10), scale=3.0, direction="X")
M["black_lacquer"] = mat_color("Black_Lacquer", (0.07, 0.06, 0.06), rough=0.25)
M["hinoki"] = mat_proc_wave("Hinoki_Wood", (0.55, 0.40, 0.24), (0.78, 0.62, 0.40), scale=5.0, direction="DIAGONAL")
M["darkwood"] = mat_proc_wave("Dark_Wood", (0.22, 0.13, 0.08), (0.38, 0.24, 0.14), scale=6.0, direction="DIAGONAL")
M["yatai_wood"] = mat_proc_wave("Yatai_Wood", (0.36, 0.22, 0.12), (0.56, 0.38, 0.22), scale=7.0, direction="DIAGONAL")
M["stone"] = mat_proc_stone("Stone_Gray", (0.38, 0.38, 0.37), (0.66, 0.65, 0.62), scale=6.0)
M["stone_light"] = mat_proc_stone("Komainu_Stone", (0.55, 0.54, 0.50), (0.80, 0.78, 0.72), scale=9.0)
M["roof_tile"] = mat_proc_brick("Roof_Tile", (0.12, 0.13, 0.15), (0.20, 0.22, 0.25), (0.05, 0.05, 0.06), scale=7.0)
M["lantern_fire"] = mat_emission("Lantern_Fire", (1.0, 0.62, 0.25), 6.0)
M["chochin"] = mat_emission("Chochin_Red", (1.0, 0.30, 0.12), 5.0)
M["moon"] = mat_emission("Moon_Glow", (1.0, 0.95, 0.75), 4.0)
M["rope"] = mat_proc_wave("Shimenawa_Straw", (0.55, 0.45, 0.22), (0.84, 0.74, 0.46), scale=40.0, direction="X", rough=0.9, dist=1.5)
M["cord"] = mat_color("Chochin_Cord", (0.10, 0.08, 0.06), rough=0.8)
M["shide"] = mat_color("Shide_Paper", (0.95, 0.95, 0.92), rough=0.9)
M["water"] = mat_transparent("Water_Clear", (0.15, 0.35, 0.45), 0.35)
M["pond_bottom"] = mat_color("Pond_Bottom", (0.03, 0.08, 0.10), rough=0.9)
M["gold"] = mat_color("Gold_Bell", (0.85, 0.65, 0.18), rough=0.3, metallic=1.0)
M["sign_text"] = mat_color("Sign_Text", (0.95, 0.92, 0.80), rough=0.6)
M["noren"] = mat_image("Noren_Cloth", "noren.png", tile=(3, 1))
M["awning"] = mat_image("Awning_Cloth", "awning.png", tile=(6, 1))
M["kouhaku"] = mat_image("Kouhaku_Maku", "kouhaku.png", tile=(1, 1))
M["ema"] = mat_image("Ema_Board", "ema.png", tile=(1, 1))
M["bark"] = mat_proc_wave("Tree_Bark", (0.16, 0.10, 0.07), (0.30, 0.20, 0.12), scale=8.0, direction="X", rough=0.95, dist=8.0)
M["leaf_green"] = mat_alpha_image("Tree_Leaf", "leaf_green.png")
M["leaf_maple"] = mat_alpha_image("Bush_Leaf", "leaf_maple.png")
M["moss"] = mat_color("Moss_Ground", (0.12, 0.20, 0.10), rough=1.0)
M["draft"] = mat_color("Draft_Gray", (0.5, 0.5, 0.5), rough=1.0)


# ------------------------------------------------------------------ コレクション
def coll(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or scene.collection).children.link(c)
    return c


C_ARCH = coll("Architecture")
C_TORII = coll("Torii")
C_NATURE = coll("Nature_Particles")
C_LANT = coll("Lanterns")
C_FEST = coll("Festival")
C_LIGHT = coll("Lights_Cameras")
C_HELP = coll("Helpers_RenderOff")
C_PROTO = coll("Protos_Excluded")
C_YATAI = coll("YataiProto", C_PROTO)
C_REF = coll("Reference_Drafts")

# ------------------------------------------------------------------ メタ情報(正解表の元)
META = {}


def reg(o, technique, should_export, why, appearance=None, extra_mats=(), inst=False, note=None):
    META[o.name] = dict(technique=technique, should_export=should_export, why=why,
                        appearance=appearance, extra_mats=[x.name for x in extra_mats], inst=inst)


def A_none():
    return {"type": "none"}


# ------------------------------------------------------------------ メッシュ構築ヘルパ
class B:
    """bmesh ビルダ。パーツを足して最後に mesh にする。mi=マテリアルスロット番号"""

    def __init__(self):
        self.bm = bmesh.new()
        self.bm.loops.layers.uv.verify()

    def _tag(self, ret, mi, smooth):
        faces = set()
        for v in ret["verts"]:
            for f in v.link_faces:
                faces.add(f)
        for f in faces:
            f.material_index = mi
            f.smooth = smooth

    def box(self, size, center=(0, 0, 0), mi=0, rot=(0, 0, 0)):
        m = (Matrix.Translation(center) @ Euler([math.radians(a) for a in rot]).to_matrix().to_4x4()
             @ Matrix.Diagonal((size[0] / 2, size[1] / 2, size[2] / 2, 1.0)))
        self._tag(bmesh.ops.create_cube(self.bm, size=2.0, matrix=m, calc_uvs=True), mi, False)

    def cyl(self, r1, r2, depth, center=(0, 0, 0), segs=16, mi=0, rot=(0, 0, 0), smooth=True, scale=(1, 1, 1)):
        m = (Matrix.Translation(center) @ Euler([math.radians(a) for a in rot]).to_matrix().to_4x4()
             @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0)))
        self._tag(bmesh.ops.create_cone(self.bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r1, radius2=r2,
                                        depth=depth, matrix=m, calc_uvs=True), mi, smooth)

    def sphere(self, r, center=(0, 0, 0), scale=(1, 1, 1), u=16, v=10, mi=0, smooth=True):
        m = Matrix.Translation(center) @ Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
        self._tag(bmesh.ops.create_uvsphere(self.bm, u_segments=u, v_segments=v, radius=r, matrix=m, calc_uvs=True),
                  mi, smooth)

    def quad(self, p0, p1, p2, p3, mi=0):
        vs = [self.bm.verts.new(p) for p in (p0, p1, p2, p3)]
        f = self.bm.faces.new(vs)
        f.material_index = mi
        uvl = self.bm.loops.layers.uv.active
        for l, uv in zip(f.loops, [(0, 0), (1, 0), (1, 1), (0, 1)]):
            l[uvl].uv = uv
        return f

    def tri(self, p0, p1, p2, mi=0):
        vs = [self.bm.verts.new(p) for p in (p0, p1, p2)]
        f = self.bm.faces.new(vs)
        f.material_index = mi
        return f

    def tube_x(self, length, r, rings=24, sides=8, center=(0, 0, 0), mi=0):
        """X 方向のチューブ(長さ方向に分割あり。カーブ変形用)"""
        prev = None
        first = None
        for i in range(rings + 1):
            x = length * i / rings
            ring = []
            for s in range(sides):
                a = 2 * math.pi * s / sides
                ring.append(self.bm.verts.new((center[0] + x, center[1] + math.cos(a) * r, center[2] + math.sin(a) * r)))
            if prev:
                for s in range(sides):
                    f = self.bm.faces.new([prev[s], prev[(s + 1) % sides], ring[(s + 1) % sides], ring[s]])
                    f.material_index = mi
                    f.smooth = True
            prev = ring

    def build(self, name, mats):
        me = bpy.data.meshes.new(name)
        self.bm.to_mesh(me)
        self.bm.free()
        for m in mats:
            me.materials.append(m)
        me.update()
        return me


def mk(name, data, collection, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), parent=None):
    o = bpy.data.objects.new(name, data)
    collection.objects.link(o)
    if parent is not None:
        o.parent = parent
    o.location = loc
    o.rotation_euler = [math.radians(a) for a in rot]
    o.scale = scale
    return o


def empty(name, collection, loc=(0, 0, 0), rot=(0, 0, 0), kind="PLAIN_AXES", size=1.0, parent=None):
    e = bpy.data.objects.new(name, None)
    collection.objects.link(e)
    if parent is not None:
        e.parent = parent
    e.empty_display_type = kind
    e.empty_display_size = size
    e.location = loc
    e.rotation_euler = [math.radians(a) for a in rot]
    return e


def mod_bevel(o, width=0.03, seg=2, name="Bevel"):
    m = o.modifiers.new(name, "BEVEL")
    m.width = width
    m.segments = seg
    m.limit_method = "ANGLE"
    return m


def mod_solid(o, thickness, offset=-1.0, name="Solidify"):
    m = o.modifiers.new(name, "SOLIDIFY")
    m.thickness = thickness
    m.offset = offset
    return m


def mod_array(o, count, offset=(1, 0, 0), relative=False, name="Array"):
    m = o.modifiers.new(name, "ARRAY")
    m.count = count
    if relative:
        m.use_relative_offset = True
        m.relative_offset_displace = offset
        m.use_constant_offset = False
    else:
        m.use_relative_offset = False
        m.use_constant_offset = True
        m.constant_offset_displace = offset
    return m


def mod_mirror(o, axes=(True, False, False), mirror_object=None, name="Mirror"):
    m = o.modifiers.new(name, "MIRROR")
    m.use_axis = axes
    if mirror_object is not None:
        m.mirror_object = mirror_object
    return m


def mod_boolean(o, other, op="DIFFERENCE", name="Boolean"):
    m = o.modifiers.new(name, "BOOLEAN")
    m.operation = op
    m.operand_type = "OBJECT"
    m.object = other
    try:
        m.solver = "EXACT"
    except Exception:
        pass
    return m


# --- カーブ
def new_curve(name, dims="3D"):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = dims
    return cu


def poly_spline(cu, pts, cyclic=False):
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for p, c in zip(sp.points, pts):
        p.co = (c[0], c[1], c[2], 1.0)
    sp.use_cyclic_u = cyclic
    return sp


def bezier_spline(cu, pts):
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(pts) - 1)
    for bp, c in zip(sp.bezier_points, pts):
        bp.co = c
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"
    return sp


def bevel_round(cu, depth, res=4, caps=True):
    cu.bevel_mode = "ROUND"
    cu.bevel_depth = depth
    cu.bevel_resolution = res
    cu.use_fill_caps = caps
    cu.resolution_u = 4


# =====================================================================================
#   ここから実際のステージ
# =====================================================================================

# --- 地面: グリッド + ソリディファイ + ブーリアン(池を抜く)。Mapping ノードで砂利をタイル状に
GX, GY, GCY = 100.0, 130.0, 5.0
bm = bmesh.new()
bm.loops.layers.uv.verify()
ret = bmesh.ops.create_grid(bm, x_segments=24, y_segments=30, size=1.0, calc_uvs=True)
for v in bm.verts:
    v.co.x *= GX / 2
    v.co.y *= GY / 2
me = bpy.data.meshes.new("Ground_mesh")
bm.to_mesh(me)
bm.free()
me.materials.append(M["gravel"])
ground = mk("Ground", me, C_ARCH, (0, GCY, 0))
mod_solid(ground, 0.8, -1.0)
POND_C = (-17.0, -6.0)
cutter_me = B()
cutter_me.cyl(5.0, 5.0, 3.0, (0, 0, 0), segs=48, smooth=False)
pond_cutter = mk("Pond_Cutter", cutter_me.build("Pond_Cutter_mesh", []), C_HELP, (POND_C[0], POND_C[1], 0.0))
pond_cutter.display_type = "WIRE"
pond_cutter.hide_render = True
mod_boolean(ground, pond_cutter)
reg(ground, "グリッド(UV あり)+ Solidify(厚み0.8)+ Boolean 差分(Pond_Cutter で池を抜く)。砂利画像は Mapping ノードで 33x43 回タイル",
    True, "画面に見える地面。Boolean の切り抜き結果が形になる", {"type": "image", "image": "gravel.png"})
reg(pond_cutter, "Boolean 用の円柱カッター。ワイヤー表示のままレンダー無効にして置いてある", False,
    "ビューポートには見える(ワイヤー)がレンダー無効の補助オブジェクト。形は地面に抜けた穴として既に反映済み", A_none())

# 池の底と水面
b = B()
b.cyl(5.2, 5.2, 0.05, (0, 0, 0), segs=48, smooth=False)
pond_bottom = mk("Pond_Bottom", b.build("Pond_Bottom_mesh", [M["pond_bottom"]]), C_ARCH, (POND_C[0], POND_C[1], -0.9))
reg(pond_bottom, "円盤。池の底が見えるように地面の穴の下に置いた", True, "見える形あり", MAT_APP["Pond_Bottom"])
b = B()
b.cyl(5.0, 5.0, 0.02, (0, 0, 0), segs=48, smooth=False)
pond_water = mk("Pond_Water", b.build("Pond_Water_mesh", [M["water"]]), C_ARCH, (POND_C[0], POND_C[1], -0.28))
reg(pond_water, "薄い円盤+半透明マテリアル(Principled の Alpha=0.35、ブレンドモード=Blend)", True,
    "見える形あり(半透明)", MAT_APP["Water_Clear"])

# --- 参道(石畳): 画像を Mapping でタイル
b = B()
b.quad((-2.8, -50, 0.03), (2.8, -50, 0.03), (2.8, 34, 0.03), (-2.8, 34, 0.03))
sando = mk("Sando", b.build("Sando_mesh", [M["paving"]]), C_ARCH)
reg(sando, "1 枚の長いクアッド。石畳の画像を Mapping ノードで 4x28 タイル(UV は 0-1 のまま)", True,
    "画面に見える参道", MAT_APP["Sando_Paving"])

# --- 飛び石: Geometry Nodes(Instance on Points)
stone_proto_b = B()
stone_proto_b.sphere(0.5, (0, 0, 0), scale=(1.0, 0.85, 0.22), u=16, v=8, mi=0)
stone_proto = mk("StepStone_Proto", stone_proto_b.build("StepStone_Proto_mesh", [M["stone"]]), C_PROTO)
reg(stone_proto, "飛び石の元(GN の Object Info で参照)。Protos 用コレクションを View Layer から除外して隠してある", False,
    "除外コレクション内の『元オブジェクト』。画面には出ず、並べた結果は StepStones 側", MAT_APP["Stone_Gray"])

pts = [(-3.6, 14.0, 0.05), (-5.2, 15.2, 0.05), (-7.0, 16.0, 0.05), (-9.0, 16.9, 0.05), (-11.0, 17.5, 0.05),
       (-13.0, 18.0, 0.05), (3.6, 1.0, 0.05), (4.9, 1.6, 0.05), (6.2, 2.0, 0.05), (7.3, 2.3, 0.05)]
sm = bpy.data.meshes.new("StepStones_points")
sm.from_pydata(pts, [], [])
step_stones = mk("StepStones", sm, C_ARCH)
GN_OK = True
try:
    ng = bpy.data.node_groups.new("StepStoneScatter", "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    oi = ng.nodes.new("GeometryNodeObjectInfo")
    oi.transform_space = "ORIGINAL"
    oi.inputs["Object"].default_value = stone_proto
    try:
        oi.inputs["As Instance"].default_value = True
    except Exception:
        pass
    iop = ng.nodes.new("GeometryNodeInstanceOnPoints")
    rnd = ng.nodes.new("FunctionNodeRandomValue")
    rnd.data_type = "FLOAT_VECTOR"
    rnd.inputs["Min"].default_value = (0, 0, 0)
    rnd.inputs["Max"].default_value = (0, 0, 6.2832)
    vec_out = [o for o in rnd.outputs if o.enabled][0]
    gout.location = (600, 0)
    iop.location = (350, 0)
    oi.location = (100, -150)
    rnd.location = (100, -350)
    ng.links.new(gin.outputs[0], iop.inputs["Points"])
    ng.links.new(oi.outputs["Geometry"], iop.inputs["Instance"])
    ng.links.new(vec_out, iop.inputs["Rotation"])
    ng.links.new(iop.outputs["Instances"], gout.inputs[0])
    gm = step_stones.modifiers.new("StoneScatter", "NODES")
    gm.node_group = ng
except Exception as ex:  # noqa
    GN_OK = False
    vnote("Geometry Nodes の構築に失敗(%s)。飛び石は Array 付きメッシュで代替" % ex, fallback=True)
reg(step_stones, "頂点だけのメッシュ + Geometry Nodes(Instance on Points + Object Info + Random Rotation)で飛び石 StepStone_Proto を並べた。"
    "インスタンスのまま(Realize しない)", True, "GN の出力インスタンスが見える形になる。並べた元は StepStone_Proto", MAT_APP["Stone_Gray"],
    extra_mats=[stone_proto], inst=True)

# --- 鳥居(メイン): カーブ+ベベル、ミラー、ベベルにオブジェクト指定
TORII_P = (0.0, -30.0, 0.0)
t_root = empty("ToriiRoot", C_TORII, TORII_P, kind="PLAIN_AXES", size=1.5)
reg(t_root, "鳥居の親にした空の Empty(Plain Axes)。子に柱・笠木・島木・貫・額束を付けた", False,
    "形を持たない親用 Empty", A_none())

cu = new_curve("ToriiPillar_cu")
poly_spline(cu, [(2.35, 0, 0.0), (2.35, 0, 4.7)])
bevel_round(cu, 0.26, 8)
cu.materials.append(M["torii_red"])
t_pillar = mk("ToriiPillar", cu, C_TORII, parent=t_root)
mod_mirror(t_pillar, (True, False, False))
reg(t_pillar, "2 点のポリカーブ(柱 1 本分)+ベベル(丸)+ Mirror モディファイア(X)で左右 2 本にした。丸ベベル+端の蓋あり", True,
    "見える柱(ミラー込みで 2 本)", MAT_APP["Torii_Vermilion"])

prof = new_curve("ToriiKasagiProfile_cu", "2D")
poly_spline(prof, [(-0.45, -0.20, 0), (0.45, -0.20, 0), (0.52, 0.05, 0), (0.0, 0.32, 0), (-0.52, 0.05, 0)], cyclic=True)
t_prof = mk("ToriiKasagiProfile", prof, C_HELP, (0, TORII_P[1], 7.5))
t_prof.hide_render = True
reg(t_prof, "笠木の断面形(閉じた 2D カーブ)。『ベベルオブジェクト』として笠木から参照。ビューポートには出しっぱなし・レンダー無効", False,
    "補助カーブ。形は笠木の断面として反映済み", A_none())
cu = new_curve("ToriiKasagi_cu")
bezier_spline(cu, [(-4.2, 0, 5.15), (-2.1, 0, 4.95), (0, 0, 4.9), (2.1, 0, 4.95), (4.2, 0, 5.15)])
cu.bevel_mode = "OBJECT"
cu.bevel_object = t_prof
cu.use_fill_caps = True
cu.resolution_u = 8
cu.materials.append(M["black_lacquer"])
t_kasagi = mk("ToriiKasagi", cu, C_TORII, parent=t_root)
reg(t_kasagi, "反り上がったベジェカーブ + ベベルオブジェクト(ToriiKasagiProfile)で断面を付けた笠木", True,
    "見える笠木", MAT_APP["Black_Lacquer"])

b = B()
b.box((7.6, 0.45, 0.30), (0, 0, 4.55), mi=0)
t_shimaki = mk("ToriiShimaki", b.build("ToriiShimaki_mesh", [M["black_lacquer"]]), C_TORII, parent=t_root)
mod_bevel(t_shimaki, 0.04, 2)
reg(t_shimaki, "ボックス + Bevel モディファイア(島木)", True, "見える島木", MAT_APP["Black_Lacquer"])

cu = new_curve("ToriiNuki_cu")
poly_spline(cu, [(-2.9, 0, 3.6), (2.9, 0, 3.6)])
bevel_round(cu, 0.14, 2)
cu.materials.append(M["torii_red"])
t_nuki = mk("ToriiNuki", cu, C_TORII, parent=t_root)
reg(t_nuki, "2 点のポリカーブ + 丸ベベル(貫)", True, "見える貫", MAT_APP["Torii_Vermilion"])

b = B()
b.box((1.1, 0.10, 0.60), (0, 0, 4.07), mi=0)
t_gaku = mk("ToriiPlaque", b.build("ToriiPlaque_mesh", [M["black_lacquer"]]), C_TORII, parent=t_root)
mod_bevel(t_gaku, 0.02, 1)
reg(t_gaku, "ボックス + Bevel(額束の額)", True, "見える額", MAT_APP["Black_Lacquer"])

# --- 千本鳥居: 複数スプラインの 1 カーブ + Array
cu = new_curve("SenbonTorii_cu")
poly_spline(cu, [(1.0, 0, 0), (1.0, 0, 2.7)])
poly_spline(cu, [(-1.0, 0, 0), (-1.0, 0, 2.7)])
poly_spline(cu, [(-1.3, 0, 2.85), (1.3, 0, 2.85)])
poly_spline(cu, [(-1.0, 0, 2.15), (1.0, 0, 2.15)])
bevel_round(cu, 0.10, 3)
cu.materials.append(M["torii_red"])
senbon = mk("SenbonTorii", cu, C_TORII, (14.0, -18.0, 0.0))
mod_array(senbon, 9, (0, 1.6, 0))
reg(senbon, "4 本のポリスプライン(柱2・笠木・貫)を 1 つのカーブに入れて丸ベベル、Array モディファイア(9 基、定数オフセット Y=1.6)で千本鳥居にした", True,
    "見える千本鳥居(Array 展開後の形)", MAT_APP["Torii_Vermilion"])

# --- 石灯籠: 1 つ作って Alt+D 相当のリンク複製(メッシュ共有)で 12 基
b = B()
b.box((0.9, 0.9, 0.25), (0, 0, 0.125), mi=0)
b.cyl(0.14, 0.14, 1.25, (0, 0, 0.875), segs=16, mi=0)
b.cyl(0.35, 0.35, 0.18, (0, 0, 1.59), segs=16, mi=0)
b.box((0.55, 0.55, 0.55), (0, 0, 1.96), mi=1)            # 火袋(発光)
for sx in (-1, 1):
    for sy in (-1, 1):
        b.box((0.08, 0.08, 0.60), (sx * 0.30, sy * 0.30, 1.97), mi=0)
b.cyl(0.85, 0.12, 0.55, (0, 0, 2.55), segs=6, mi=0, smooth=False)   # 笠
b.sphere(0.11, (0, 0, 2.90), u=12, v=8, mi=0)                       # 宝珠
lantern_mesh = b.build("IshiDoro_mesh", [M["stone"], M["lantern_fire"]])
lanterns = []
ly = [-22, -12, -2, 8, 18, 28]
i = 0
for yv in ly:
    for xv in (-4.4, 4.4):
        i += 1
        o = bpy.data.objects.new("IshiDoro_%02d" % i, lantern_mesh)   # 同じメッシュを共有 = リンク複製
        C_LANT.objects.link(o)
        o.location = (xv, yv, 0.0)
        o.rotation_euler = (0, 0, math.radians(rng.choice([0, 15, 30, 45])))
        mod_bevel(o, 0.025, 2)
        lanterns.append(o)
        reg(o, "石灯籠(土台・竿・中台・火袋・笠・宝珠を 1 メッシュにまとめたもの)をリンク複製(メッシュ共有 x12)+各 Bevel モディファイア。"
            "火袋だけ発光マテリアルの 2 スロット", True, "見える灯籠(リンク複製の 1 基)", MAT_APP["Stone_Gray"],
            extra_mats=[])

# --- 玉垣(リンク複製 x5、Array)
b = B()
b.box((0.14, 0.14, 1.10), (0, 0, 0.55), mi=0)
b.box((1.0, 0.08, 0.08), (0.5, 0, 0.95), mi=0)
b.box((1.0, 0.08, 0.08), (0.5, 0, 0.55), mi=0)
fence_mesh = b.build("Tamagaki_bay_mesh", [M["darkwood"]])
fence_defs = [("Tamagaki_W", (-12, 32, 0), 90, 26), ("Tamagaki_E", (12, 32, 0), 90, 26), ("Tamagaki_N", (-12, 58, 0), 0, 24),
              ("Tamagaki_SL", (-12, 32, 0), 0, 9), ("Tamagaki_SR", (3, 32, 0), 0, 9)]
for nm, loc, rz, cnt in fence_defs:
    o = bpy.data.objects.new(nm, fence_mesh)
    C_ARCH.objects.link(o)
    o.location = loc
    o.rotation_euler = (0, 0, math.radians(rz))
    mod_array(o, cnt, (1.0, 0, 0))
    reg(o, "柱 1 本+貫 2 本の 1 区画メッシュをリンク複製(5 オブジェクトで共有)し、Array モディファイアで長さを出した", True,
        "見える玉垣", MAT_APP["Dark_Wood"])

# --- 本殿
b = B()
b.box((16, 11, 1.0), (0, 0, 0), mi=0)
honden_base = mk("Honden_Base", b.build("Honden_Base_mesh", [M["stone"]]), C_ARCH, (0, 44, 0.5))
mod_bevel(honden_base, 0.05, 2)
reg(honden_base, "ボックス + Bevel(基壇)", True, "見える基壇", MAT_APP["Stone_Gray"])

b = B()
for k in range(5):
    # 手前ほど低く、奥ほど高い 5 段(基壇 y=38.5 の手前に 1m ずつ)
    b.box((4.0, 1.0, 0.2 * (k + 1)), (0, 38.0 - 1.0 * (4 - k), 0.1 * (k + 1)), mi=0)
steps = mk("Honden_Steps", b.build("Honden_Steps_mesh", [M["stone"]]), C_ARCH)
mod_bevel(steps, 0.02, 1)
reg(steps, "5 段のボックスを 1 メッシュに + Bevel(階段)", True, "見える階段", MAT_APP["Stone_Gray"])

h_center = empty("Honden_Center", C_HELP, (0, 44, 1.0), kind="CUBE", size=0.5)
reg(h_center, "本殿の柱を左右ミラーするための基準 Empty(Mirror の『ミラーオブジェクト』に指定)。ビューポートには見えるがレンダー無効", False,
    "形を持たない基準 Empty", A_none())
h_center.hide_render = True
b = B()
b.cyl(0.28, 0.28, 4.0, (-6, 3.8, 2.0), segs=16, mi=0)
honden_pillars = mk("Honden_Pillars", b.build("Honden_Pillars_mesh", [M["torii_red"]]), C_ARCH, (0, 44, 1.0))
mod_array(honden_pillars, 4, (4.0, 0, 0))
mod_mirror(honden_pillars, (False, True, False), mirror_object=h_center)
reg(honden_pillars, "柱 1 本のメッシュ + Array(X 方向 4 本)+ Mirror(ミラーオブジェクト=Honden_Center で前後)で 8 本", True,
    "見える柱 8 本", MAT_APP["Torii_Vermilion"])

b = B()
b.box((12.0, 7.0, 3.6), (0, 0, 0), mi=0)
honden_walls = mk("Honden_Walls", b.build("Honden_Walls_mesh", [M["hinoki"]]), C_ARCH, (0, 44, 2.8))
door_cut = B()
door_cut.box((3.0, 1.2, 2.6), (0, 0, 0), mi=0)
door_cutter = mk("Honden_DoorCutter", door_cut.build("Honden_DoorCutter_mesh", []), C_HELP, (0, 40.5, 2.3))
mod_boolean(honden_walls, door_cutter)
door_cutter.hide_set(True)
door_cutter.hide_render = True
reg(honden_walls, "ボックス + Boolean 差分(Honden_DoorCutter で正面に入口を開けた)", True, "見える壁", MAT_APP["Hinoki_Wood"])
reg(door_cutter, "入口を抜く Boolean 用カッター。目のアイコンで隠してある(レンダーも切ってある)", False,
    "目のアイコンで隠した補助(切り抜き結果は壁に反映済み)", A_none())


def roof_mesh(name, ex, ey, rx, ze, zr, mat):
    bmx = bmesh.new()
    e = [bmx.verts.new(p) for p in [(-ex, -ey, ze), (ex, -ey, ze), (ex, ey, ze), (-ex, ey, ze)]]
    r0 = bmx.verts.new((-rx, 0, zr))
    r1 = bmx.verts.new((rx, 0, zr))
    bmx.faces.new([e[0], e[1], r1, r0])
    bmx.faces.new([e[2], e[3], r0, r1])
    bmx.faces.new([e[3], e[0], r0])
    bmx.faces.new([e[1], e[2], r1])
    me2 = bpy.data.meshes.new(name)
    bmx.to_mesh(me2)
    bmx.free()
    me2.materials.append(mat)
    return me2


honden_roof = mk("Honden_Roof", roof_mesh("Honden_Roof_mesh", 9.5, 7.5, 7.0, 5.0, 8.4, M["roof_tile"]), C_ARCH, (0, 44, 0))
mod_solid(honden_roof, 0.35, -1.0)
mod_bevel(honden_roof, 0.05, 1)
reg(honden_roof, "寄棟の屋根を bmesh で 6 頂点 4 面だけ作り、Solidify(厚み)+ Bevel。瓦は Brick Texture(プロシージャル)", True,
    "見える屋根", MAT_APP["Roof_Tile"])

b = B()
b.box((2.4, 1.0, 0.8), (0, 0, 0), mi=0)
b.box((2.5, 1.1, 0.06), (0, 0, 0.43), mi=0)
saisen = mk("Saisen_Box", b.build("Saisen_Box_mesh", [M["darkwood"]]), C_ARCH, (0, 39.6, 1.4))
mod_bevel(saisen, 0.02, 1)
reg(saisen, "ボックス 2 つ(本体+蓋)+ Bevel(賽銭箱)", True, "見える賽銭箱", MAT_APP["Dark_Wood"])

b = B()
b.sphere(0.28, (0, 0, 0), u=20, v=12, mi=0)
suzu = mk("Suzu_Bell", b.build("Suzu_Bell_mesh", [M["gold"]]), C_ARCH, (0, 39.2, 4.0))
reg(suzu, "UV 球(金属質の金色マテリアル)", True, "見える鈴", MAT_APP["Gold_Bell"])

# --- しめ縄: カーブ(ベベルにオブジェクト指定)+ 紙垂(リンク複製 + Solidify)
sh_prof = new_curve("ShimenawaProfile_cu", "2D")
poly_spline(sh_prof, [(0.14 * math.cos(2 * math.pi * k / 10), 0.14 * math.sin(2 * math.pi * k / 10), 0) for k in range(10)], cyclic=True)
sh_prof_o = mk("ShimenawaProfile", sh_prof, C_HELP, (6, 40.0, 7.0))
sh_prof_o.hide_render = True
reg(sh_prof_o, "しめ縄の断面(円)の 2D カーブ。ベベルオブジェクトとして参照。ビューポートに出しっぱなし・レンダー無効", False,
    "補助カーブ", A_none())
cu = new_curve("Shimenawa_cu")
bezier_spline(cu, [(-3.5, 40.0, 4.75), (0.0, 40.0, 4.35), (3.5, 40.0, 4.75)])
cu.bevel_mode = "OBJECT"
cu.bevel_object = sh_prof_o
cu.use_fill_caps = True
cu.resolution_u = 12
cu.materials.append(M["rope"])
shimenawa = mk("Shimenawa", cu, C_ARCH)
reg(shimenawa, "垂れ下がるベジェカーブ + ベベルオブジェクト(ShimenawaProfile)。縄の撚りは Wave テクスチャで表現", True, "見えるしめ縄", MAT_APP["Shimenawa_Straw"])

shide_b = B()
zz = [0.0, -0.2, -0.4, -0.6, -0.8]
xs = [0.0, 0.07, -0.07, 0.07, 0.0]
for k in range(4):
    shide_b.quad((xs[k] - 0.12, 0, zz[k]), (xs[k] + 0.12, 0, zz[k]), (xs[k + 1] + 0.12, 0, zz[k + 1]), (xs[k + 1] - 0.12, 0, zz[k + 1]))
shide_mesh = shide_b.build("Shide_mesh", [M["shide"]])
for k, xv in enumerate([-2.4, -0.8, 0.8, 2.4]):
    o = bpy.data.objects.new("Shide_%d" % (k + 1), shide_mesh)
    C_ARCH.objects.link(o)
    o.location = (xv, 39.98, 4.5 - 0.1 * (1 if k in (1, 2) else 0))
    o.rotation_euler = (0, 0, math.radians(rng.uniform(-20, 20)))
    mod_solid(o, 0.01, 0.0)
    reg(o, "ジグザグの短冊メッシュをリンク複製(x4)+ Solidify で薄い厚み(紙垂)", True, "見える紙垂", MAT_APP["Shide_Paper"])

# --- 提灯(大) リンク複製 x2
b = B()
b.sphere(0.5, (0, 0, 0), scale=(0.85, 0.85, 1.15), u=20, v=12, mi=0)
b.cyl(0.18, 0.18, 0.08, (0, 0, 0.62), segs=12, mi=1)
b.cyl(0.18, 0.18, 0.08, (0, 0, -0.62), segs=12, mi=1)
chochin_big_mesh = b.build("ChochinBig_mesh", [M["chochin"], M["black_lacquer"]])
for nm, xv in (("ChochinBig_L", -5.0), ("ChochinBig_R", 5.0)):
    o = bpy.data.objects.new(nm, chochin_big_mesh)
    C_FEST.objects.link(o)
    o.location = (xv, 39.4, 3.9)
    reg(o, "楕円の UV 球(発光マテリアル)+上下の黒い金具。リンク複製 x2", True, "見える提灯(発光)", MAT_APP["Chochin_Red"],
        extra_mats=[])

# --- 手水舎: Boolean で水盤をくり抜く、Mirror で柱 4 本、屋根
b = B()
b.box((2.4, 1.2, 0.7), (0, 0, 0), mi=0)
basin = mk("Chozuya_Basin", b.build("Chozuya_Basin_mesh", [M["stone"]]), C_ARCH, (9.0, 2.0, 0.35))
bc = B()
bc.box((2.0, 0.8, 0.5), (0, 0, 0), mi=0)
basin_cutter = mk("Chozuya_BasinCutter", bc.build("Chozuya_BasinCutter_mesh", []), C_HELP, (9.0, 2.0, 0.62))
basin_cutter.hide_viewport = True
basin_cutter.hide_render = True
mod_boolean(basin, basin_cutter)
mod_bevel(basin, 0.03, 1)
reg(basin, "ボックス + Boolean 差分(Chozuya_BasinCutter)+ Bevel(水盤)", True, "見える水盤", MAT_APP["Stone_Gray"])
reg(basin_cutter, "水盤のくり抜き用ボックス。モニターのアイコン(ビューポート無効)とレンダー無効の両方を切ってある", False,
    "ビューポート・レンダーとも無効の補助オブジェクト", A_none())
b = B()
b.box((1.9, 0.7, 0.04), (0, 0, 0), mi=0)
choz_water = mk("Chozuya_Water", b.build("Chozuya_Water_mesh", [M["water"]]), C_ARCH, (9.0, 2.0, 0.55))
reg(choz_water, "薄いボックス+半透明マテリアル(水面)", True, "見える水面(半透明)", MAT_APP["Water_Clear"])
b = B()
b.box((0.22, 0.22, 2.8), (2.0, 1.4, 1.4), mi=0)
choz_posts = mk("Chozuya_Posts", b.build("Chozuya_Posts_mesh", [M["darkwood"]]), C_ARCH, (9.0, 2.0, 0.0))
mod_mirror(choz_posts, (True, True, False))
reg(choz_posts, "柱 1 本のボックス + Mirror(X と Y 同時)で 4 本", True, "見える柱 4 本", MAT_APP["Dark_Wood"])


def pyramid_roof(name, ex, ey, ze, zt, mat):
    bmx = bmesh.new()
    e = [bmx.verts.new(p) for p in [(-ex, -ey, ze), (ex, -ey, ze), (ex, ey, ze), (-ex, ey, ze)]]
    a = bmx.verts.new((0, 0, zt))
    for k in range(4):
        bmx.faces.new([e[k], e[(k + 1) % 4], a])
    me2 = bpy.data.meshes.new(name)
    bmx.to_mesh(me2)
    bmx.free()
    me2.materials.append(mat)
    return me2


choz_roof = mk("Chozuya_Roof", pyramid_roof("Chozuya_Roof_mesh", 2.6, 2.0, 2.8, 3.6, M["roof_tile"]), C_ARCH, (9.0, 2.0, 0.0))
mod_solid(choz_roof, 0.15, -1.0)
reg(choz_roof, "四角錐を bmesh で作り Solidify(手水舎の屋根)", True, "見える屋根", MAT_APP["Roof_Tile"])

# --- 神楽殿(ステージ)
b = B()
b.box((10, 8, 0.9), (0, 0, 0), mi=0)
kagura_floor = mk("Kagura_Floor", b.build("Kagura_Floor_mesh", [M["hinoki"]]), C_ARCH, (-19, 18, 0.45))
mod_bevel(kagura_floor, 0.04, 2)
reg(kagura_floor, "ボックス + Bevel(神楽殿の床)", True, "見える床", MAT_APP["Hinoki_Wood"])
b = B()
b.box((0.35, 0.35, 4.2), (4.3, 3.7, 2.1), mi=0)
kagura_posts = mk("Kagura_Posts", b.build("Kagura_Posts_mesh", [M["torii_red"]]), C_ARCH, (-19, 18, 0.9))
mod_mirror(kagura_posts, (True, True, False))
reg(kagura_posts, "柱 1 本 + Mirror(X,Y)で 4 本", True, "見える柱 4 本", MAT_APP["Torii_Vermilion"])
kr = mk("Kagura_Roof", pyramid_roof("Kagura_Roof_mesh", 6.2, 5.0, 5.1, 6.9, M["roof_tile"]), C_ARCH, (-19, 18, 0.0))
mod_solid(kr, 0.3, -1.0)
mod_bevel(kr, 0.04, 1)
reg(kr, "四角錐 + Solidify + Bevel(神楽殿の屋根)", True, "見える屋根", MAT_APP["Roof_Tile"])
b = B()
b.quad((-4.1, 0, 0), (4.1, 0, 0), (4.1, 0, 3.2), (-4.1, 0, 3.2))
kcur = mk("Kagura_Curtain", b.build("Kagura_Curtain_mesh", [M["kouhaku"]]), C_ARCH, (-23.2, 18, 1.0), rot=(0, 0, 90))
reg(kcur, "1 枚のクアッド(紅白幕の画像貼り・UV 0-1)", True, "見える幕", MAT_APP["Kouhaku_Maku"])

# --- 屋台(ローカルのコレクションを Empty でインスタンス) x3
b = B()
b.box((3.0, 0.9, 0.9), (0, -0.6, 0.45), mi=0)
b.box((3.0, 0.1, 2.0), (0, 0.8, 1.0), mi=0)
for sx in (-1, 1):
    for sy in (-0.8, 0.8):
        b.box((0.10, 0.10, 2.4), (sx * 1.45, sy, 1.2), mi=0)
y_body = mk("Yatai_Body", b.build("Yatai_Body_mesh", [M["yatai_wood"]]), C_YATAI)
reg(y_body, "屋台の本体(カウンター・背板・柱)を 1 メッシュに。YataiProto コレクション(View Layer から除外)に入れて Empty でインスタンスした", False,
    "除外コレクション内の『元オブジェクト』。並べた結果は Yatai_A/B/C", MAT_APP["Yatai_Wood"])
b = B()
b.quad((-1.7, -1.2, 2.2), (1.7, -1.2, 2.2), (1.7, 1.0, 2.55), (-1.7, 1.0, 2.55))
y_roof = mk("Yatai_Awning", b.build("Yatai_Awning_mesh", [M["awning"]]), C_YATAI)
mod_solid(y_roof, 0.04, 0.0)
reg(y_roof, "傾けた 1 枚のクアッド(日除け)+ Solidify。除外コレクション内の元オブジェクト", False,
    "除外コレクション内の『元オブジェクト』。並べた結果は Yatai_A/B/C", MAT_APP["Awning_Cloth"])
b = B()
b.quad((-1.45, -1.12, 1.55), (1.45, -1.12, 1.55), (1.45, -1.12, 2.2), (-1.45, -1.12, 2.2))
y_noren = mk("Yatai_Noren", b.build("Yatai_Noren_mesh", [M["noren"]]), C_YATAI)
reg(y_noren, "のれんのクアッド(画像貼り)。除外コレクション内の元オブジェクト", False,
    "除外コレクション内の『元オブジェクト』。並べた結果は Yatai_A/B/C", MAT_APP["Noren_Cloth"])
yatai_defs = [("Yatai_A", (-8.5, -22.0, 0.0), 90), ("Yatai_B", (-8.5, -15.0, 0.0), 90), ("Yatai_C", (8.5, -19.0, 0.0), -90)]
yatai_empties = []
for nm, loc, rz in yatai_defs:
    e = empty(nm, C_FEST, loc, (0, 0, rz), kind="PLAIN_AXES", size=1.0)
    e.instance_type = "COLLECTION"
    e.instance_collection = C_YATAI
    yatai_empties.append(e)
    reg(e, "Empty の『コレクションをインスタンス化』で YataiProto(本体・日除け・のれん)を置いた", True,
        "Empty 自体は形が無いが、インスタンス先の形が画面に出る(出るのはこの Empty 1 つ分)", MAT_APP["Noren_Cloth"],
        extra_mats=[y_body, y_roof, y_noren], inst=True)

# --- 狛犬: 外部ライブラリ(別 .blend)のコレクションをリンクして Empty でインスタンス
kc = coll("KomainuSet")
b = B()
b.box((1.2, 1.6, 0.9), (0, 0, 0.45), mi=0)
b.box((1.0, 1.4, 0.1), (0, 0, 0.95), mi=0)
kped = mk("Komainu_Pedestal", b.build("Komainu_Pedestal_mesh", [M["stone_light"]]), kc)
b = B()
b.sphere(0.45, (0, 0.1, 1.5), scale=(1.0, 1.5, 1.0), u=16, v=10, mi=0)
b.sphere(0.36, (0, -0.55, 2.0), scale=(1.0, 1.0, 1.0), u=14, v=10, mi=0)
b.cyl(0.10, 0.10, 0.9, (-0.26, -0.45, 1.2), segs=8, mi=0)
b.cyl(0.10, 0.10, 0.9, (0.26, -0.45, 1.2), segs=8, mi=0)
kbeast = mk("Komainu_Beast", b.build("Komainu_Beast_mesh", [M["stone_light"]]), kc)
bpy.data.libraries.write(LIBBLEND, {kc}, fake_user=True, compress=False)
for o in list(kc.objects):
    me_ = o.data
    bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.meshes.remove(me_)
bpy.data.collections.remove(kc)
bpy.data.materials.remove(M["stone_light"])
with bpy.data.libraries.load(LIBBLEND, link=True, relative=True) as (src, dst):
    dst.collections = ["KomainuSet"]
lib_coll = dst.collections[0]
komainu_empties = []
for nm, loc, rz in (("Komainu_L", (-5.8, -26.0, 0.0), 20), ("Komainu_R", (5.8, -26.0, 0.0), -20)):
    e = empty(nm, C_ARCH, loc, (0, 0, rz), kind="PLAIN_AXES", size=1.0)
    e.instance_type = "COLLECTION"
    e.instance_collection = lib_coll
    komainu_empties.append(e)
    reg(e, "別 .blend(lib_komainu.blend)のコレクション KomainuSet をライブラリリンクし、Empty のコレクションインスタンスで配置", True,
        "Empty 自体は形が無いが、リンク先(台座+獣)が画面に出る", MAT_APP["Komainu_Stone"], inst=True)
MAT_APP["Komainu_Stone"] = {"type": "procedural", "dominant_rgb": mix_srgb((0.55, 0.54, 0.50), (0.80, 0.78, 0.72), 0.5)}
for e in komainu_empties:
    META[e.name]["appearance"] = MAT_APP["Komainu_Stone"]
for lo in lib_coll.objects:
    reg(lo, "リンク元ライブラリ(lib_komainu.blend)の KomainuSet に入っている元オブジェクト。シーンのコレクションには入っておらず、Komainu_L/R の Empty を通してだけ出る",
        False, "ライブラリ内の『元オブジェクト』(シーンに直接は置かれていない)。並べた結果は Komainu_L / Komainu_R", MAT_APP["Komainu_Stone"])

# --- 提灯の列: Array + Curve モディファイア(カーブに沿って垂らす)
# 提灯 1 個ぶんのメッシュ(球)を Array で並べ、紐は別メッシュ(Curve で変形)にして Array しない
def chochin_row2(tag, loc, length, count, sag):
    step = length / count
    path = new_curve("ChochinPath_%s_cu" % tag)
    bezier_spline(path, [(0, 0, 0), (length / 2, 0, -sag), (length, 0, 0)])
    path.resolution_u = 24
    po = mk("ChochinPath_%s" % tag, path, C_HELP, loc)
    po.hide_render = True
    reg(po, "提灯の列を垂らすための誘導カーブ(ベジェ)。Curve モディファイアの『カーブオブジェクト』。ビューポートに出しっぱなし・レンダー無効", False,
        "補助カーブ(ベベル/押し出し無しで形も無い)", A_none())
    b2 = B()
    b2.sphere(0.34, (step / 2, 0, -0.42), scale=(0.9, 0.9, 1.2), u=14, v=10, mi=0)
    ro = mk("ChochinRow_%s" % tag, b2.build("ChochinRow_%s_mesh" % tag, [M["chochin"]]), C_FEST, loc)
    mod_array(ro, count, (step, 0, 0))
    cm = ro.modifiers.new("Curve", "CURVE")
    cm.object = po
    cm.deform_axis = "POS_X"
    reg(ro, "提灯 1 個のメッシュ + Array(%d 個)+ Curve モディファイア(誘導カーブ ChochinPath_%s)で、たるんだ紐に沿って吊るした。発光マテリアル" % (count, tag),
        True, "見える提灯の列(発光)", MAT_APP["Chochin_Red"])
    # 紐
    b3 = B()
    b3.tube_x(length, 0.03, rings=40, sides=6, center=(0, 0, 0), mi=0)
    co = mk("ChochinCord_%s" % tag, b3.build("ChochinCord_%s_mesh" % tag, [M["cord"]]), C_FEST, loc)
    cm2 = co.modifiers.new("Curve", "CURVE")
    cm2.object = po
    cm2.deform_axis = "POS_X"
    reg(co, "細いチューブ(長さ方向に分割)+ Curve モディファイア(同じ ChochinPath_%s)で提灯を吊る紐" % tag, True, "見える紐", MAT_APP["Chochin_Cord"])
    return ro, po


chochin_row2("A", (-6.3, -24.0, 4.6), 12.6, 12, 1.0)
chochin_row2("B", (-6.3, -12.0, 4.6), 12.6, 12, 1.0)

b = B()
b.cyl(0.12, 0.12, 5.0, (0, 0, 2.5), segs=10, mi=0)
pole_mesh = b.build("ChochinPole_mesh", [M["darkwood"]])
for tag, yv in (("A", -24.0), ("B", -12.0)):
    for sx, nm in ((-6.3, "L"), (6.3, "R")):
        o = bpy.data.objects.new("ChochinPole_%s_%s" % (tag, nm), pole_mesh)
        C_FEST.objects.link(o)
        o.location = (sx, yv, 0.0)
        reg(o, "細い円柱のメッシュをリンク複製(4 本で共有)。提灯の紐を張る柱", True, "見える柱", MAT_APP["Dark_Wood"])

# --- 看板(テキスト)
b = B()
b.box((0.18, 0.18, 2.4), (-1.0, 0, 1.2), mi=0)
b.box((0.18, 0.18, 2.4), (1.0, 0, 1.2), mi=0)
b.box((2.4, 0.12, 0.9), (0, -0.04, 1.75), mi=0)
sign = mk("SignBoard", b.build("SignBoard_mesh", [M["darkwood"]]), C_FEST, (-5.5, -33.0, 0.0))
mod_bevel(sign, 0.015, 1)
reg(sign, "柱 2 本+板のボックスを 1 メッシュに + Bevel(看板)", True, "見える看板の板", MAT_APP["Dark_Wood"])
tcu = bpy.data.curves.new("SignText_cu", "FONT")
tcu.body = "OMATSURI"
tcu.size = 0.5
tcu.extrude = 0.02
tcu.align_x = "CENTER"
tcu.align_y = "CENTER"
tcu.materials.append(M["sign_text"])
sign_text = mk("SignText", tcu, C_FEST, (0, -0.12, 1.75), rot=(90, 0, 0), parent=sign)
reg(sign_text, "テキストオブジェクト(FONT)。看板の子。押し出し 0.02", True, "見える文字", MAT_APP["Sign_Text"])

# --- 絵馬掛け(Array で並べる + リンク複製で 2 段)
b = B()
b.box((0.10, 0.10, 2.0), (-0.4, 0, 1.0), mi=0)
b.box((0.10, 0.10, 2.0), (3.6, 0, 1.0), mi=0)
b.box((4.2, 0.12, 0.10), (1.6, 0, 2.0), mi=0)
b.box((4.0, 0.06, 0.06), (1.6, 0, 1.1), mi=0)
b.box((4.0, 0.06, 0.06), (1.6, 0, 1.6), mi=0)
rack = mk("EmaRack", b.build("EmaRack_mesh", [M["darkwood"]]), C_FEST, (4.5, 30.0, 0.0))
reg(rack, "ボックスの組み合わせ 1 メッシュ(絵馬掛けの枠)", True, "見える枠", MAT_APP["Dark_Wood"])
b = B()
b.quad((-0.17, 0, -0.14), (0.17, 0, -0.14), (0.17, 0, 0.14), (-0.17, 0, 0.14), mi=0)
ema_mesh = b.build("EmaPlate_mesh", [M["ema"]])
for k, zv in enumerate((1.45, 0.95)):
    o = bpy.data.objects.new("EmaPlates_Row%d" % (k + 1), ema_mesh)
    C_FEST.objects.link(o)
    o.location = (4.5 + 0.1, 29.96, zv)
    mod_array(o, 8, (0.46, 0, 0))
    mod_solid(o, 0.01, 0.0)
    reg(o, "絵馬 1 枚のクアッド(画像貼り)をリンク複製(2 段で共有)+ Array(8 枚)+ Solidify", True, "見える絵馬", MAT_APP["Ema_Board"])

# --- 月(発光)
b = B()
b.sphere(6.0, (0, 0, 0), u=24, v=16, mi=0)
moon = mk("Moon", b.build("Moon_mesh", [M["moon"]]), C_ARCH, (-34.0, 135.0, 52.0))
reg(moon, "遠くに置いた大きな UV 球(発光マテリアル)。背景の月", True, "見える形あり(発光)", MAT_APP["Moon_Glow"])

# --- 木: パーティクル(ヘア)をオブジェクトで描画。葉はアルファ付き画像
b = B()
b.cyl(0.28, 0.12, 3.4, (0, 0, 1.7), segs=8, mi=0)
for k in range(72):
    # 球状に分布する葉カード
    while True:
        p = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.8, 1)))
        if p.length <= 1.0:
            break
    c = Vector((0, 0, 4.9)) + p * 1.9
    yaw = rng.uniform(0, 2 * math.pi)
    tilt = rng.uniform(-0.6, 0.6)
    mrot = Matrix.Translation(c) @ Euler((tilt, 0, yaw)).to_matrix().to_4x4()
    h = 0.75
    pp = [mrot @ Vector(q) for q in [(-h, 0, -h), (h, 0, -h), (h, 0, h), (-h, 0, h)]]
    b.quad(pp[0][:], pp[1][:], pp[2][:], pp[3][:], mi=1)
tree_proto = mk("TreeProto", b.build("TreeProto_mesh", [M["bark"], M["leaf_green"]]), C_PROTO)
reg(tree_proto, "木 1 本ぶん(幹=円錐+葉カード 72 枚)を 1 メッシュに。幹はプロシージャル、葉はアルファ画像。パーティクルの『インスタンスオブジェクト』。"
    "Protos 用コレクションを View Layer から除外して隠してある", False,
    "除外コレクション内の『元オブジェクト』。並べた結果は TreeEmitter 側", MAT_APP["Tree_Bark"])


def band_mesh(name, rects, nx_per_m=0.12):
    bmx = bmesh.new()
    for (x0, y0, x1, y1) in rects:
        sx = max(1, int((x1 - x0) * nx_per_m))
        sy = max(1, int((y1 - y0) * nx_per_m))
        g = bmesh.ops.create_grid(bmx, x_segments=sx, y_segments=sy, size=1.0)
        for v in g["verts"]:
            v.co.x = x0 + (v.co.x + 1) / 2 * (x1 - x0)
            v.co.y = y0 + (v.co.y + 1) / 2 * (y1 - y0)
    me2 = bpy.data.meshes.new(name)
    bmx.to_mesh(me2)
    bmx.free()
    return me2


def add_hair(obj, name, proto, count, length, size, size_rand, seed):
    mod = obj.modifiers.new(name, "PARTICLE_SYSTEM")
    ps = mod.particle_system
    st = ps.settings
    st.name = name + "_settings"
    st.type = "HAIR"
    st.count = count
    st.hair_length = length
    st.emit_from = "FACE"
    st.use_even_distribution = True
    st.render_type = "OBJECT"
    st.instance_object = proto
    st.particle_size = size
    st.size_random = size_rand
    st.display_method = "RENDER"
    st.use_advanced_hair = True
    st.use_rotations = True
    st.rotation_mode = "NONE"             # ヘアの向きで回転させない(木が横倒しにならないように)
    st.use_rotation_instance = False
    st.phase_factor_random = 2.0
    ps.seed = seed
    return ps


tree_me = band_mesh("TreeEmitter_mesh", [(-46, -50, -27, 68), (27, -50, 46, 68), (-27, 56, 27, 68)])
tree_me.materials.append(M["moss"])
tree_em = mk("TreeEmitter", tree_me, C_NATURE, (0, 0, 0.05))
TREE_COUNT = 190
add_hair(tree_em, "TreeScatter", tree_proto, TREE_COUNT, 1.0, 1.0, 0.45, 3)
reg(tree_em, "苔色の帯状メッシュ(参道の両脇と奥)をエミッタにし、パーティクル(ヘア)の描画を『オブジェクト』にして TreeProto を 190 本散らした。"
    "エミッタ自体の面も描画する", True, "木のインスタンス+エミッタの面が見える", MAT_APP["Moss_Ground"], extra_mats=[tree_proto], inst=True)

# 低木(紅葉): エミッタ自体は描画しない
b = B()
for k in range(36):
    while True:
        p = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.3, 1)))
        if p.length <= 1.0:
            break
    c = Vector((0, 0, 0.55)) + p * 0.55
    yaw = rng.uniform(0, 2 * math.pi)
    mrot = Matrix.Translation(c) @ Euler((rng.uniform(-0.5, 0.5), 0, yaw)).to_matrix().to_4x4()
    h = 0.3
    pp = [mrot @ Vector(q) for q in [(-h, 0, -h), (h, 0, -h), (h, 0, h), (-h, 0, h)]]
    b.quad(pp[0][:], pp[1][:], pp[2][:], pp[3][:], mi=0)
bush_proto = mk("BushProto", b.build("BushProto_mesh", [M["leaf_maple"]]), C_PROTO)
reg(bush_proto, "低木(紅葉の葉カード 36 枚)の元。除外コレクション内", False,
    "除外コレクション内の『元オブジェクト』。並べた結果は BushEmitter 側", MAT_APP["Bush_Leaf"])
bush_me = band_mesh("BushEmitter_mesh", [(-7.5, -50, -5.5, -28), (5.5, -50, 7.5, -28), (-7.5, 8, -5.5, 30), (5.5, 8, 7.5, 30)], 0.5)
bush_em = mk("BushEmitter", bush_me, C_NATURE, (0, 0, 0.04))
BUSH_COUNT = 110
bps = add_hair(bush_em, "BushScatter", bush_proto, BUSH_COUNT, 1.0, 1.0, 0.5, 8)
bush_em.show_instancer_for_render = False
reg(bush_em, "細長い帯メッシュをエミッタにし、ヘア+オブジェクト描画で BushProto を 110 個散らした。『エミッタを描画しない』設定(Object の show_instancer_for_render=False)",
    True, "低木のインスタンスが見える(エミッタの面そのものはレンダーされない)", MAT_APP["Bush_Leaf"], extra_mats=[bush_proto], inst=True)

# --- ライトとカメラ
def light(name, kind, loc, energy, color, rot=None, target=None, size=None):
    ld = bpy.data.lights.new(name, kind)
    ld.energy = energy
    ld.color = color
    o = bpy.data.objects.new(name, ld)
    C_LIGHT.objects.link(o)
    o.location = loc
    if target is not None:
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    elif rot is not None:
        o.rotation_euler = [math.radians(a) for a in rot]
    if size is not None and hasattr(ld, "shadow_soft_size"):
        ld.shadow_soft_size = size
    return o


L = []
L.append(light("Moon_Sun", "SUN", (0, 0, 30), 1.2, (0.55, 0.65, 1.0), rot=(-62, 0, 20)))
L.append(light("Fill_Sun", "SUN", (0, 0, 30), 0.35, (0.65, 0.75, 1.0), rot=(55, 0, -15)))
L.append(light("Honden_Spot", "SPOT", (0, 31, 8.0), 7000, (1.0, 0.85, 0.6), target=(0, 41, 2.5)))
L[-1].data.spot_size = math.radians(60)
L[-1].data.spot_blend = 0.5
for k, (xv, yv) in enumerate([(-3, -23), (3, -23), (-3, -11), (3, -11), (-6, -19), (6, -17), (-4.4, 8), (4.4, 18)]):
    L.append(light("Warm_Point_%d" % (k + 1), "POINT", (xv, yv, 3.5), 900, (1.0, 0.55, 0.28), size=0.6))
for o in L:
    reg(o, "ライト(夜祭りの雰囲気用)", False, "ライトは形を持たない", A_none())

cam_target = empty("CamTarget", C_LIGHT, (0.5, 25.0, 4.2), kind="SPHERE", size=0.5)
reg(cam_target, "カメラの Track To の向き先に使う Empty", False, "形を持たない Empty", A_none())
cd = bpy.data.cameras.new("Camera_Main")
cd.lens = 22.0
cd.clip_end = 600.0
cam = bpy.data.objects.new("Camera_Main", cd)
C_LIGHT.objects.link(cam)
cam.location = (-2.5, -50.0, 3.0)
tc_ = cam.constraints.new("TRACK_TO")
tc_.target = cam_target
tc_.track_axis = "TRACK_NEGATIVE_Z"
tc_.up_axis = "UP_Y"
scene.camera = cam
reg(cam, "メインカメラ(Track To で CamTarget を向く)", False, "カメラは形を持たない", A_none())
cd2 = bpy.data.cameras.new("Camera_Alt")
cd2.lens = 35.0
cam2 = bpy.data.objects.new("Camera_Alt", cd2)
C_LIGHT.objects.link(cam2)
cam2.location = (30, -10, 6)
cam2.rotation_euler = (Vector((0, 20, 3)) - Vector(cam2.location)).to_track_quat("-Z", "Y").to_euler()
cam2.hide_set(True)
reg(cam2, "予備カメラ。目のアイコンで隠してある", False, "カメラは形を持たない(かつ隠れている)", A_none())
stage_origin = empty("StageOrigin", C_LIGHT, (0, 0, 0), kind="ARROWS", size=2.0)
reg(stage_origin, "ステージ原点の目印(Arrows の Empty)", False, "形を持たない Empty", A_none())

# --- 下書き・参考・ガイド
b = B()
b.box((16, 11, 1.0), (0, 44, 0.5), mi=0)
b.box((14, 8, 7.0), (0, 44, 4.5), mi=0)
b.box((3, 3, 5), (0, -30, 2.5), mi=0)
draft1 = mk("Draft_BlockLayout", b.build("Draft_BlockLayout_mesh", [M["draft"]]), C_ARCH)
draft1.hide_set(True)
draft1.hide_render = True
reg(draft1, "配置を考えるための仮の大きな箱(下書き)。目のアイコンで隠し(レンダーも切り)、コレクションは表示のまま", False,
    "目のアイコンで隠した下書き → 出ないのが正しい", A_none())

b = B()
b.box((5.0, 0.5, 5.2), (0, 0, 2.6), mi=0)
draft2 = mk("Draft_OldTorii", b.build("Draft_OldTorii_mesh", [M["draft"]]), C_REF, (0, -34, 0))
reg(draft2, "最初に作った古い鳥居の仮ブロック。Reference_Drafts コレクションごと目のアイコンで隠してある", False,
    "隠したコレクション内の下書き → 出ないのが正しい", A_none())
b = B()
b.box((10, 10, 0.5), (0, 0, 0), mi=0)
draft3 = mk("Draft_SlopeTest", b.build("Draft_SlopeTest_mesh", [M["draft"]]), C_REF, (30, 30, 0.2))
draft3.hide_viewport = True
draft3.hide_render = True
reg(draft3, "傾斜を試した板。ビューポート無効+レンダー無効にしてある", False, "ビューポート・レンダーとも無効 → 出ないのが正しい", A_none())

ref_img = bpy.data.images.load(os.path.join(TEXDIR, "reference_plan.png"), check_existing=True)
ref_img.filepath = bpy.path.relpath(os.path.join(TEXDIR, "reference_plan.png"))
ref_e = bpy.data.objects.new("Ref_PlanImage", None)
C_REF.objects.link(ref_e)
ref_e.empty_display_type = "IMAGE"
ref_e.data = ref_img
ref_e.empty_display_size = 80.0
ref_e.location = (0, 0, 0.3)
reg(ref_e, "配置図スケッチを貼った参照画像 Empty(Image)。モデリングの下敷き", False,
    "参照画像の Empty はレンダーに出ず形も無い(しかもコレクションごと隠してある)", {"type": "none"})

b = B()
b.box((4, 4, 4), (0, 0, 0), mi=0)
guide_box = mk("Guide_CollisionBox", b.build("Guide_CollisionBox_mesh", [M["draft"]]), C_HELP, (20, 40, 2))
guide_box.display_type = "BOUNDS"
guide_box.hide_render = True
reg(guide_box, "あたり判定の目安のボックス。バウンディングボックス表示でレンダー無効", False,
    "ビューポートに見える(枠表示)がレンダー無効の補助オブジェクト", A_none())
b = B()
b.quad((-45, -45, 0.1), (45, -45, 0.1), (45, 60, 0.1), (-45, 60, 0.1))
guide_area = mk("Guide_Boundary", b.build("Guide_Boundary_mesh", [M["draft"]]), C_HELP)
guide_area.display_type = "WIRE"
guide_area.hide_render = True
reg(guide_area, "ステージ範囲のガイド(ワイヤー表示の平面)。レンダー無効", False,
    "ビューポートに見える(ワイヤー)がレンダー無効の補助オブジェクト", A_none())

# ------------------------------------------------------------------ ワールド・レンダー設定
world = bpy.data.worlds[0] if bpy.data.worlds else bpy.data.worlds.new("World")
scene.world = world
try:
    if hasattr(world, "use_nodes"): world.use_nodes = True   # 6.0 で属性ごと削除予定
except Exception:
    pass
wn = world.node_tree
for n in list(wn.nodes):
    wn.nodes.remove(n)
bgn = wn.nodes.new("ShaderNodeBackground")
bgn.inputs["Color"].default_value = (0.012, 0.02, 0.06, 1.0)
bgn.inputs["Strength"].default_value = 1.0
wout = wn.nodes.new("ShaderNodeOutputWorld")
wn.links.new(bgn.outputs["Background"], wout.inputs["Surface"])

eng_ids = [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items]
for cand in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    if cand in eng_ids:
        scene.render.engine = cand
        break
vnote("EEVEE のエンジン ID は版で違う(4.2=BLENDER_EEVEE_NEXT / 5.x=BLENDER_EEVEE)。この版では %s を hasattr 相当の列挙チェックで選んだ" % scene.render.engine)
vnote("Material.shadow_method は 4.2 にだけある(5.x には無い)。この版では%s" % ("HASHED を設定した" if hasattr(bpy.types.Material, "shadow_method") else "設定しなかった(属性が無い)"))
if bpy.app.version >= (5, 0, 0):
    vnote("Material.use_nodes は 5.x で非推奨(6.0 で削除予定)の警告が出るが、設定自体は動く。ノードツリーは最初から作られている")
else:
    vnote("Material.use_nodes = True でノードツリーを作る(4.2 の通常の作法)")
scene.render.resolution_x = 960
scene.render.resolution_y = 540
scene.render.resolution_percentage = 100

# ------------------------------------------------------------------ コレクションの表示設定
lcs = view_layer.layer_collection.children
lcs["Protos_Excluded"].exclude = True              # 元オブジェクト置き場: View Layer から除外
lcs["Reference_Drafts"].hide_viewport = True       # 目のアイコンで隠す
C_REF.hide_render = True                           # コレクション単位でレンダーも切る(各オブジェクトの hide_render は False のまま)
view_layer.update()

# ------------------------------------------------------------------ manifest 生成
dg = bpy.context.evaluated_depsgraph_get()
dg.update()


def corners_world(ob, mat):
    return [mat @ Vector(c) for c in ob.bound_box]


def own_geometry(o):
    """(頂点数, bbox 角のリスト) 評価後(モディファイア込み)"""
    if o.type not in {"MESH", "CURVE", "FONT", "SURFACE", "META"}:
        return 0, []
    try:
        ev = o.evaluated_get(dg)
        me2 = ev.to_mesh()
        n = len(me2.vertices)
        if n == 0:
            ev.to_mesh_clear()
            return 0, []
        # 範囲(bbox)は、評価後メッシュの頂点から求める。ev.bound_box は、カーブにモディファイア(Mirror・Array)を掛けた形を含まないことがある
        co = np.empty(n * 3, dtype=np.float32)
        me2.vertices.foreach_get("co", co)
        ev.to_mesh_clear()
        co = co.reshape(-1, 3).astype(np.float64)
        mw = np.array(ev.matrix_world, dtype=np.float64)
        wpts = co @ mw[:3, :3].T + mw[:3, 3]
        lo, hi = wpts.min(axis=0), wpts.max(axis=0)
        return n, [Vector((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    except Exception:
        if o.type == "MESH":
            return len(o.data.vertices), corners_world(o, o.matrix_world)
        return 0, []


inst_data = {}
self_geo = {}      # カーブ/テキストの評価後メッシュ(自分自身のインスタンスとして届く分): 持ち主名 -> {"verts", "pts"}
for inst in dg.object_instances:
    if not inst.is_instance:
        continue
    par = inst.parent
    if par is None:
        continue
    key = par.original.name
    ob = inst.object
    if ob.original == par.original:
        # カーブ/テキストは評価後ジオメトリが『自分自身のインスタンス』として列挙される。本物のインスタンスではない(個数には数えない)が、
        # 形の範囲(bbox)の正解には要る。これを使わないと、モディファイア(Mirror・Array)の効いた形ではなく、原点の位置になってしまう
        try:
            nv0 = len(ob.data.vertices) if ob.type == "MESH" else 0
        except Exception:
            nv0 = 0
        if nv0:
            sg = self_geo.setdefault(key, {"verts": 0, "pts": []})
            sg["verts"] += nv0
            sg["pts"] += corners_world(ob, inst.matrix_world)
        continue
    try:
        nv = len(ob.data.vertices) if ob.type == "MESH" else 0
    except Exception:
        nv = 0
    d = inst_data.setdefault(key, {"count": 0, "verts": 0, "pts": []})
    d["count"] += 1
    d["verts"] += nv
    if nv:
        d["pts"] += corners_world(ob, inst.matrix_world)


def mats_of(o):
    names = []
    if o.type in {"MESH", "CURVE", "FONT", "SURFACE"}:
        names = [s.material.name for s in o.material_slots if s.material]
    return names


def mats_of_collection(c, seen=None):
    out = []
    for ob in c.all_objects:
        out += mats_of(ob)
    return list(dict.fromkeys(out))


LCMAP = {}


def _walk_lc(lc, ex=False, hv=False):
    ex2 = ex or lc.exclude
    hv2 = hv or lc.hide_viewport
    LCMAP[lc.name] = (ex2, hv2)
    for ch in lc.children:
        _walk_lc(ch, ex2, hv2)


_walk_lc(view_layer.layer_collection)


def obj_state(o):
    try:
        eye = o.hide_get()
    except Exception:
        eye = None
    in_vl = o.name in view_layer.objects
    cols = list(o.users_collection)
    return {
        "hide_viewport": bool(o.hide_viewport), "hide_render": bool(o.hide_render), "hide_eye": eye,
        "in_view_layer": in_vl, "display_type": o.display_type,
        "collections": [c.name for c in cols],
        "collection_excluded": any(LCMAP.get(c.name, (False, False))[0] for c in cols),
        "collection_hidden_viewport": any(LCMAP.get(c.name, (False, False))[1] for c in cols),
        "collection_hide_render": any(bool(c.hide_render) for c in cols),
        "visible_get": bool(in_vl and o.visible_get()),
    }


objects_out = []
total_verts = 0
inst_objs = {}
ordered = sorted(bpy.data.objects, key=lambda x: x.name)
# 作成順を保つ(名前順だと読みにくいので META 登録順)
reg_order = list(META.keys())
missing = [o.name for o in bpy.data.objects if o.name not in META]
extra = [n for n in META if n not in bpy.data.objects]
assert not missing, "META 未登録のオブジェクト: %s" % missing
assert not extra, "META にあるが存在しないオブジェクト: %s" % extra

for name in reg_order:
    o = bpy.data.objects[name]
    meta = META[name]
    own_n, own_pts = own_geometry(o)
    if own_n == 0 and name in self_geo:
        own_n, own_pts = self_geo[name]["verts"], list(self_geo[name]["pts"])
    idata = inst_data.get(name)
    n_total = own_n
    pts = list(own_pts)
    instances = None
    if idata:
        n_total += idata["verts"]
        pts += idata["pts"]
        instances = 1 if o.instance_type == "COLLECTION" else idata["count"]
    if o.type == "EMPTY" and not pts:
        pts = [o.matrix_world.translation]
    if o.type in {"LIGHT", "CAMERA"}:
        pts = [o.matrix_world.translation]
    if not pts:
        pts = [o.matrix_world.translation]
    mn = [min(p[i] for p in pts) for i in range(3)]
    mx = [max(p[i] for p in pts) for i in range(3)]
    center = [round((a + b_) / 2, 3) for a, b_ in zip(mn, mx)]
    mats = mats_of(o)
    if o.type == "EMPTY" and o.instance_type == "COLLECTION" and o.instance_collection is not None:
        mats = mats_of_collection(o.instance_collection)
    parts = []
    for mn_ in mats + [x for xo in meta["extra_mats"] for x in mats_of(bpy.data.objects[xo])]:
        if mn_ in MAT_APP and mn_ not in [p["material"] for p in parts]:
            parts.append({"material": mn_, "appearance": MAT_APP[mn_]})
    app = meta["appearance"] if meta["appearance"] is not None else (parts[0]["appearance"] if parts else A_none())
    row = {
        "name": name, "type": o.type, "technique": meta["technique"],
        "should_export": meta["should_export"], "why": meta["why"],
        "appearance": app,
        "world_bbox_center": center,
        "approx_vertex_count": int(n_total),
        "own_vertex_count": int(own_n),
        "materials": mats,
        "parts": parts,
        "modifiers": [m.type for m in o.modifiers],
        "state": obj_state(o),
        "parent": o.parent.name if o.parent else None,
    }
    if o.type in {"MESH", "CURVE", "FONT"}:
        row["data_name"] = o.data.name
        row["data_users"] = o.data.users
    if instances is not None:
        row["instances"] = int(instances)
        row["instance_vertex_count"] = int(idata["verts"])
    if o.instance_type == "COLLECTION" and o.instance_collection is not None:
        row["instance_collection"] = o.instance_collection.name
        row["instance_collection_linked"] = bool(o.instance_collection.library)
    if o.type == "EMPTY" and o.empty_display_type == "IMAGE":
        row["empty_image"] = o.data.name if o.data else None
    if len(o.particle_systems):
        row["particle_systems"] = [{"name": ps.name, "count": ps.settings.count, "type": ps.settings.type,
                                    "render_type": ps.settings.render_type,
                                    "instance_object": ps.settings.instance_object.name,
                                    "render_emitter": bool(o.show_instancer_for_render)} for ps in o.particle_systems]
    objects_out.append(row)
    if o.type in {"MESH", "CURVE", "FONT"} or idata:
        total_verts += int(n_total) if o.type != "EMPTY" else int(n_total)
    elif o.type == "EMPTY" and idata:
        total_verts += int(n_total)

# 頂点総数(描画される分だけ): should_export の行の approx_vertex_count 合計
total_exported = sum(r["approx_vertex_count"] for r in objects_out if r["should_export"])
total_all = sum(r["approx_vertex_count"] for r in objects_out)

NOTES += [
    "rgb / dominant_rgb は sRGB 表示値(0-1)。Blender のノード内はリニアなので、マテリアルは sRGB を変換して設定してある。",
    "procedural の dominant_rgb は、ランプ両端色をリニアで 50% 混ぜた『目安』(ノイズ等の分布が均一とみなした推定)。厳密な平均色ではない。",
    "approx_vertex_count は『評価後(モディファイア・インスタンス展開後)』の頂点数。インスタンスの持ち主の行は展開後の合計、own_vertex_count は持ち主自身の分。",
    "world_bbox_center は評価後ジオメトリ(インスタンス展開込み)の AABB 中心(ワールド座標)。ライト・カメラ・形の無い Empty はその位置。",
    "instances: パーティクル/GN は展開された個数。コレクションインスタンスの Empty は『その Empty が置いた回数 = 1』(中身は instance_vertex_count)。",
    "リンク複製(Alt+D)は別オブジェクトとして並べた(各行 should_export=true)。共有メッシュは data_name / data_users で確認できる。",
    "元オブジェクト置き場 Protos_Excluded は View Layer から『除外』(チェックを外す)してあり、そこの TreeProto / BushProto / StepStone_Proto / YataiProto 内は should_export=false。",
    "看板の文字は ASCII('OMATSURI')。標準フォントに CJK が無く、環境依存を避けるため。",
    "ライト 11 灯・カメラ 2 台・補助 Empty は should_export=false。リンク元ライブラリ内の Komainu_Pedestal / Komainu_Beast は bpy.data.objects には現れるが、シーンには直接置かれていないので should_export=false(出るのは Empty 経由のみ)。",
    "状態の見方: hide_eye=目のアイコン(View Layer 上の非表示)/ hide_viewport=モニターのアイコン / hide_render=カメラのアイコン / in_view_layer=View Layer から除外されていないか / collection_* = 入っているコレクション側の除外・非表示・レンダー無効 / visible_get = 結局ビューポートで見えているか。",
    "BushEmitter は『エミッタを描画しない』設定のため、エミッタの平面はレンダーされず低木だけが出る(should_export は低木のインスタンスの意味で true)。",
    "地面は Solidify → Boolean の順。池の穴は Boolean の結果として形に出る。Pond_Cutter はワイヤー表示のままレンダー無効。",
]
NOTES += ["[版メモ] " + m for m in VER_NOTES]
if not FALLBACKS:
    NOTES.append("[版メモ] この版(%s)では、どの要素も迂回なしで同じ作り方(GN・パーティクル・Curve/Mirror/Array/Boolean/Solidify/Bevel・ライブラリリンク・テキスト)で作れた。" % VERSION)

manifest = {
    "stage": "shrine", "title": "神社の境内・夜祭り(和風・屋外ステージ)",
    "scene_camera": scene.camera.name,
    "blender_version": VERSION,
    "objects": objects_out,
    "images": IMAGES,
    "libraries": [os.path.basename(LIBBLEND)],
    "counts": {"objects": len(objects_out), "should_export_true": sum(1 for r in objects_out if r["should_export"]),
               "should_export_false": sum(1 for r in objects_out if not r["should_export"]),
               "approx_vertices_exported": total_exported, "approx_vertices_all_rows": total_all},
    "notes": NOTES,
}
with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=1)

bpy.ops.file.make_paths_relative()
bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=False, relative_remap=True)
print("MAKE_SHRINE_DONE version=%s objects=%d vertices_exported=%d" % (VERSION, len(objects_out), total_exported))
