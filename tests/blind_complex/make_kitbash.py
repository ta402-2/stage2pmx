"""
make_kitbash.py  -  "よそから持ってきた素材の寄せ集め（配布ステージの改造風）" の複雑なテスト用ステージを作る。

生成:
  <Blender> -b --factory-startup -P make_kitbash.py -- <出力フォルダ>
    -> <出力フォルダ>/kitbash.blend      (メインのシーン。ライブラリをリンクで参照する)
       <出力フォルダ>/lib_assets.blend   (リンク元のライブラリ .blend。同じフォルダの相対パスで参照)
       <出力フォルダ>/textures/*         (外部参照のテクスチャ。パターンで区別できる)
       <出力フォルダ>/manifest.json      (正解表)

検証 (開き直して manifest と実ファイルが一致するか確認する):
  <Blender> -b --factory-startup <出力フォルダ>/kitbash.blend -P make_kitbash.py -- <出力フォルダ> --verify [--render <png>]

Blender 4.2 と 5.2 の両方で動く。版の違いは hasattr / try で分岐し、差が出たものは notes に書く。
manifest の world_bbox_*, approx_vertex_count, instances は「全部を一時的に表示状態にして
モディファイア・拘束・アニメーション・ドライバー・パーティクル・ジオメトリノードを評価した後の
depsgraph」から実測する（--verify でも同じ関数で測り直して比較する）。
"""
import bpy
import bmesh
import sys
import os
import json
import math
import random
import time
import shutil
import struct
import contextlib
import numpy as np
from mathutils import Vector, Matrix, Euler

BV = bpy.app.version
IS5 = BV[0] >= 5
ARGV = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
MODE = 'verify' if '--verify' in ARGV else 'make'
RENDER_PNG = None
if '--render' in ARGV:
    RENDER_PNG = ARGV[ARGV.index('--render') + 1]
ARGS = [a for a in ARGV if not a.startswith('--') and a != RENDER_PNG]
OUT = os.path.abspath(ARGS[0]) if ARGS else os.path.abspath('kitbash_out')
TEXDIR = os.path.join(OUT, 'textures')
BLEND = os.path.join(OUT, 'kitbash.blend')
LIBBLEND = os.path.join(OUT, 'lib_assets.blend')
MANIFEST = os.path.join(OUT, 'manifest.json')

STAGE_KEY = 'kitbash_courtyard'
SCENE_NAME = 'Stage'
VL_NAME = 'ViewLayer'
FRAME_NOW = 1           # 開いたときの現在フレーム (パーティクルは開始フレームでないと実体が出ないため 1)。アニメーションはフレーム 1 で評価する
GEOM_TYPES = {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'}

UVNAMES = ['UVMap', 'Map1', 'UV1', 'テクスチャ用UV', 'UV_Channel_1', 'uv_diffuse', 'UVMap.001', 'ＵＶ０', 'Texcoord0', 'tex_uv',
           'UV Map', 'diffuseUV', 'UVChannel_0', 'ＵＶマップ.001']
UVCOUNT = [0]
NOTES = []
ROWS = []        # 登録された行 (obj への参照を持つ)
IMGINFO = []     # 作った画像ファイルの一覧
RAWFIX = []      # (obj, 素の location) アニメ/ドライバーの評価で原本に書き戻される値を、保存前に元に戻す


def note(s):
    if s not in NOTES:
        NOTES.append(s)


def log(*a):
    print('[kitbash]', *a, flush=True)


# ----------------------------------------------------------------------------
# 色
# ----------------------------------------------------------------------------
def s2l(c):
    c = float(c)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def l2s(c):
    c = float(c)
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1 / 2.4)) - 0.055


def s2l_np(a):
    a = np.asarray(a, dtype=np.float64)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def rgb8(r, g, b):
    return (r / 255.0, g / 255.0, b / 255.0)


def lin4(rgb):
    return (s2l(rgb[0]), s2l(rgb[1]), s2l(rgb[2]), 1.0)


def r3(t):
    return [round(float(x), 4) for x in t]


def jp(s):
    """Blender の ID 名は 63 バイトまで。超える名前はここで気づく。"""
    assert len(s.encode('utf-8')) <= 63, (s, len(s.encode('utf-8')))
    return s


# ----------------------------------------------------------------------------
# テクスチャのパターン (numpy)。値は sRGB エンコード済みの見た目 (0..1)
# ----------------------------------------------------------------------------
def C(r, g, b):
    return np.array([r, g, b], dtype=np.float64) / 255.0


def _yx(w, h):
    y, x = np.mgrid[0:h, 0:w]
    return x.astype(np.float64), y.astype(np.float64)


def marker(img, col=(1.0, 0.0, 1.0), size=0.12):
    """向きが分かるように、画像の隅に非対称のマーカーを入れる。"""
    h, w = img.shape[:2]
    s = int(w * size)
    img[h - s:h, 0:s, :3] = np.array(col)
    img[h - s:h - s + max(2, s // 5), 0:s * 2, :3] = np.array(col)
    return img


def pat_bricks(w, h, c1, c2, mortar, rows=8, cols=4, seed=1):
    rs = np.random.RandomState(seed)
    x, y = _yx(w, h)
    bh, bw = h / rows, w / cols
    row = (y // bh).astype(int)
    xs = (x + (row % 2) * bw / 2) % w
    col = (xs // bw).astype(int)
    fx, fy = (xs % bw) / bw, (y % bh) / bh
    mort = (fx < 0.06) | (fy < 0.10)
    tint = rs.rand(rows, cols + 1)[row, col][..., None]
    base = c1[None, None, :] * (1 - tint) + c2[None, None, :] * tint
    return np.where(mort[..., None], mortar[None, None, :], base)


def pat_wood(w, h, c1, c2, seed=2):
    rs = np.random.RandomState(seed)
    x, y = _yx(w, h)
    wob = np.sin(y / h * 6.28 * 3 + rs.rand() * 6) * 0.02 + np.sin(y / h * 6.28 * 11) * 0.005
    g = np.sin((x / w + wob) * 6.28 * 14) * 0.5 + 0.5
    g = g * 0.7 + rs.rand(h, w) * 0.15
    return c1[None, None, :] * (1 - g[..., None]) + c2[None, None, :] * g[..., None]


def pat_checker(w, h, c1, c2, n=8):
    x, y = _yx(w, h)
    m = ((x // (w / n)).astype(int) + (y // (h / n)).astype(int)) % 2
    return np.where(m[..., None] == 0, c1[None, None, :], c2[None, None, :])


def pat_stripes(w, h, c1, c2, n=10, diag=False):
    x, y = _yx(w, h)
    t = (x + y) if diag else x
    m = ((t // (w / n)).astype(int)) % 2
    return np.where(m[..., None] == 0, c1[None, None, :], c2[None, None, :])


def pat_dots(w, h, bg, fg, n=6):
    x, y = _yx(w, h)
    fx, fy = (x / (w / n)) % 1 - 0.5, (y / (h / n)) % 1 - 0.5
    m = (fx * fx + fy * fy) < 0.12
    return np.where(m[..., None], fg[None, None, :], bg[None, None, :])


def pat_scales(w, h, c1, c2, n=8):
    x, y = _yx(w, h)
    row = (y / (h / n)).astype(int)
    fx = ((x / (w / n)) + (row % 2) * 0.5) % 1.0
    fy = (y / (h / n)) % 1.0
    d = np.sqrt((fx - 0.5) ** 2 + (fy - 0.0) ** 2)
    t = np.clip(d * 1.4, 0, 1)[..., None]
    return c1[None, None, :] * (1 - t) + c2[None, None, :] * t


def pat_plaster(w, h, c1, c2, seed=3):
    rs = np.random.RandomState(seed)
    n = rs.rand(h, w)
    n = (n + np.roll(n, 1, 0) + np.roll(n, 1, 1) + np.roll(n, (1, 1), (0, 1))) / 4.0
    return c1[None, None, :] * (1 - n[..., None]) + c2[None, None, :] * n[..., None]


def pat_sky(w, h, top, bottom):
    x, y = _yx(w, h)
    t = (y / (h - 1))[..., None]
    img = bottom[None, None, :] * (1 - t) + top[None, None, :] * t
    rs = np.random.RandomState(5)
    for _ in range(14):  # 雲っぽい楕円
        cx, cy = rs.rand() * w, (0.45 + rs.rand() * 0.4) * h
        rx, ry = 20 + rs.rand() * 50, 6 + rs.rand() * 10
        m = (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2) < 1.0
        img[m] = img[m] * 0.4 + 0.6
    return img


def pat_arrows(w, h, bg, fg):
    """右向き矢印 + 左上の F 字。鏡像・回転が見分けられる。"""
    x, y = _yx(w, h)
    img = np.tile(bg[None, None, :], (h, w, 1))
    shaft = (np.abs(y - h / 2) < h * 0.08) & (x > w * 0.15) & (x < w * 0.7)
    head = (x >= w * 0.7) & (x < w * 0.92) & (np.abs(y - h / 2) < (w * 0.92 - x) * 0.6)
    img[shaft | head] = fg
    f1 = (x > w * 0.08) & (x < w * 0.14) & (y > h * 0.62) & (y < h * 0.92)
    f2 = (x > w * 0.08) & (x < w * 0.30) & (y > h * 0.86) & (y < h * 0.92)
    f3 = (x > w * 0.08) & (x < w * 0.24) & (y > h * 0.76) & (y < h * 0.81)
    img[f1 | f2 | f3] = fg
    return img


def pat_rings(w, h, c1, c2, n=5):
    x, y = _yx(w, h)
    d = np.sqrt((x - w / 2) ** 2 + (y - h / 2) ** 2) / (w / 2)
    m = (np.floor(d * n).astype(int)) % 2
    return np.where(m[..., None] == 0, c1[None, None, :], c2[None, None, :])


def pat_tartan(w, h, c1, c2, c3):
    x, y = _yx(w, h)
    a = (np.sin(x / w * 6.28 * 6) > 0.2)
    b = (np.sin(y / h * 6.28 * 6) > 0.2)
    img = np.tile(c1[None, None, :], (h, w, 1))
    img[a] = c2
    img[b] = c3
    img[a & b] = (c2 + c3) / 2
    return img


def pat_gradient_h(w, h, c1, c2):
    x, y = _yx(w, h)
    t = (x / (w - 1))[..., None]
    return c1[None, None, :] * (1 - t) + c2[None, None, :] * t


def alpha_leaves(w, h, seed=7):
    """透過 PNG 用: 葉っぱ形に不透明、それ以外は透明。"""
    rs = np.random.RandomState(seed)
    x, y = _yx(w, h)
    a = np.zeros((h, w))
    for _ in range(9):
        cx, cy = 0.15 * w + rs.rand() * 0.7 * w, 0.15 * h + rs.rand() * 0.7 * h
        ang = rs.rand() * 3.14
        dx, dy = x - cx, y - cy
        u = dx * math.cos(ang) + dy * math.sin(ang)
        v = -dx * math.sin(ang) + dy * math.cos(ang)
        a[((u / (w * 0.16)) ** 2 + (v / (w * 0.06)) ** 2) < 1.0] = 1.0
    return a


def rgba(rgb, alpha=None):
    h, w = rgb.shape[:2]
    out = np.ones((h, w, 4), dtype=np.float32)
    out[..., :3] = np.clip(rgb, 0, 1)
    if alpha is not None:
        out[..., 3] = alpha
    return out


# ----------------------------------------------------------------------------
# 画像の保存 / 読み込み
# ----------------------------------------------------------------------------
_TMP_SCENE = None
FMTS = {'png': 'PNG', 'jpg': 'JPEG', 'tga': 'TARGA', 'bmp': 'BMP', 'exr': 'OPEN_EXR', 'webp': 'WEBP', 'tif': 'TIFF'}


def _tmp_scene():
    global _TMP_SCENE
    if _TMP_SCENE is None:
        s = bpy.data.scenes.new('_tmp_imgsave')
        s.view_settings.view_transform = 'Standard'
        s.view_settings.look = 'None'
        s.view_settings.exposure = 0.0
        s.view_settings.gamma = 1.0
        s.display_settings.display_device = 'sRGB'
        _TMP_SCENE = s
    return _TMP_SCENE


def png_bit_depth(path):
    with open(path, 'rb') as f:
        head = f.read(26)
    if head[:8] == b'\x89PNG\r\n\x1a\n':
        return head[24], head[25]  # bit depth, color type
    return None, None


def save_tex(fname, arr, mode='RGB', depth='8', note_text=None):
    """arr: (h,w,4) float32。8bit 系は byte バッファで、16bit PNG / EXR は float バッファで保存する。"""
    os.makedirs(TEXDIR, exist_ok=True)
    ext = fname.rsplit('.', 1)[-1].lower()
    fmt = FMTS[ext]
    h, w = arr.shape[:2]
    data = arr.astype(np.float32).copy()
    if mode == 'RGB':
        data[..., 3] = 1.0
    float_buf = (depth in ('16', '32')) or fmt == 'OPEN_EXR'
    if fmt == 'OPEN_EXR':
        # EXR はリニア値で保存される。見た目が同じになるよう sRGB -> リニアにし、ハイライトだけ 1 を超えさせる
        lin = s2l_np(data[..., :3]).astype(np.float32)
        hi = (lin.mean(axis=2) > 0.75)
        lin[hi] *= 2.5
        data[..., :3] = lin
    s = _tmp_scene()
    img = bpy.data.images.new('_tmp_' + fname, w, h, alpha=(mode == 'RGBA'), float_buffer=float_buf)
    img.pixels.foreach_set(data.ravel())
    st = s.render.image_settings
    st.file_format = fmt
    st.color_mode = mode
    st.color_depth = depth
    if fmt == 'JPEG':
        st.quality = 92
    elif fmt == 'PNG':
        st.compression = 15
    elif fmt == 'OPEN_EXR':
        st.exr_codec = 'ZIP'
    elif fmt == 'WEBP':
        st.quality = 95
    elif fmt == 'TIFF':
        try:
            st.tiff_codec = 'NONE'
        except Exception:
            pass
    path = os.path.join(TEXDIR, fname)
    img.save_render(path, scene=s)
    bpy.data.images.remove(img)
    info = {'file': fname, 'format': fmt, 'size': [w, h], 'color_mode_requested': mode, 'depth_requested': depth}
    if fmt == 'PNG':
        bd, ct = png_bit_depth(path)
        info['png_bit_depth'] = bd
        info['png_color_type'] = ct  # 2=RGB 6=RGBA 0=gray
    if note_text:
        info['note'] = note_text
    IMGINFO.append(info)
    return path


def img_info(fname):
    for i in IMGINFO:
        if i['file'] == fname:
            return i
    i = {'file': fname}
    IMGINFO.append(i)
    return i


def load_img(fname, colorspace=None, alpha_mode=None):
    """textures/ の画像を読み込み、相対パスにする。同じファイルを複数回呼ぶと wood.jpg.001 のように重複する。"""
    p = os.path.join(TEXDIR, fname)
    img = bpy.data.images.load(p, check_existing=False)
    img.filepath = bpy.path.relpath(p)
    if colorspace:
        img.colorspace_settings.name = colorspace
    if alpha_mode:
        img.alpha_mode = alpha_mode
    return img


# ----------------------------------------------------------------------------
# マテリアル
# ----------------------------------------------------------------------------
def new_mat(name):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        if hasattr(m, "use_nodes"): m.use_nodes = True   # 6.0 で属性ごと削除予定
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    out.location = (700, 0)
    return m, nt, out


def principled(nt, loc=(300, 0)):
    b = nt.nodes.new('ShaderNodeBsdfPrincipled')
    b.location = loc
    return b


def set_in(node, name, value):
    if name in node.inputs:
        node.inputs[name].default_value = value
        return True
    return False


def mat_color(name, srgb, rough=0.6, metal=0.0):
    m, nt, out = new_mat(name)
    b = principled(nt)
    set_in(b, 'Base Color', lin4(srgb))
    set_in(b, 'Roughness', rough)
    set_in(b, 'Metallic', metal)
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    m.diffuse_color = lin4(srgb)
    return m


def mat_image(name, img, uv=None, mapping_scale=None, tint=None, rough=0.7, alpha_link=False, mix_cutout=False,
              emission=False, interpolation='Linear'):
    """画像テクスチャ -> Base Color。uv があれば UV Map ノードで UV 名を明示する。"""
    m, nt, out = new_mat(name)
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = img
    tex.location = (-300, 0)
    tex.interpolation = interpolation
    vec_src = None
    use_uv_node = True
    if uv == 'AUTO':
        # 他ソフト由来らしく、材質ごとに UV マップ名をバラバラにする。3 つに 1 つは UV Map ノードを置かず「レンダーのアクティブな UV」に任せる
        uv = UVNAMES[UVCOUNT[0] % len(UVNAMES)]
        use_uv_node = (UVCOUNT[0] % 3 != 2)
        UVCOUNT[0] += 1
    if uv:
        m['kb_uv'] = uv
    if uv and use_uv_node:
        un = nt.nodes.new('ShaderNodeUVMap')
        un.uv_map = uv
        un.location = (-800, 0)
        vec_src = un.outputs['UV']
    if mapping_scale is not None:
        mp = nt.nodes.new('ShaderNodeMapping')
        mp.location = (-550, 0)
        mp.inputs['Scale'].default_value = mapping_scale
        if vec_src is None:
            tc = nt.nodes.new('ShaderNodeTexCoord')
            tc.location = (-800, -200)
            vec_src = tc.outputs['UV']
        nt.links.new(vec_src, mp.inputs['Vector'])
        vec_src = mp.outputs['Vector']
    if vec_src is not None:
        nt.links.new(vec_src, tex.inputs['Vector'])
    col_out = tex.outputs['Color']
    if tint is not None:
        mx = nt.nodes.new('ShaderNodeMix')
        mx.data_type = 'RGBA'
        mx.blend_type = 'MULTIPLY'
        mx.location = (0, 0)
        mx.inputs['Factor'].default_value = 1.0
        nt.links.new(col_out, mx.inputs['A'])
        mx.inputs['B'].default_value = lin4(tint)
        col_out = mx.outputs['Result']
    if emission:
        em = nt.nodes.new('ShaderNodeEmission')
        em.location = (300, 0)
        nt.links.new(col_out, em.inputs['Color'])
        em.inputs['Strength'].default_value = 1.0
        nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
        return m
    if mix_cutout:
        tr = nt.nodes.new('ShaderNodeBsdfTransparent')
        df = nt.nodes.new('ShaderNodeBsdfDiffuse')
        ms = nt.nodes.new('ShaderNodeMixShader')
        tr.location, df.location, ms.location = (100, -250), (100, 0), (450, 0)
        nt.links.new(col_out, df.inputs['Color'])
        nt.links.new(tex.outputs['Alpha'], ms.inputs['Fac'])
        nt.links.new(tr.outputs['BSDF'], ms.inputs[1])
        nt.links.new(df.outputs['BSDF'], ms.inputs[2])
        nt.links.new(ms.outputs['Shader'], out.inputs['Surface'])
    else:
        b = principled(nt)
        nt.links.new(col_out, b.inputs['Base Color'])
        set_in(b, 'Roughness', rough)
        if alpha_link:
            nt.links.new(tex.outputs['Alpha'], b.inputs['Alpha'])
        nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    if alpha_link or mix_cutout:
        if hasattr(m, 'surface_render_method'):
            m.surface_render_method = 'DITHERED'
        if hasattr(m, 'blend_method') and not IS5:
            m.blend_method = 'HASHED'
        m.use_backface_culling = False
    return m


def mat_transparent(name, srgb, alpha):
    m, nt, out = new_mat(name)
    b = principled(nt)
    set_in(b, 'Base Color', lin4(srgb))
    set_in(b, 'Alpha', alpha)
    set_in(b, 'Roughness', 0.05)
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    if hasattr(m, 'surface_render_method'):
        m.surface_render_method = 'BLENDED'
    if hasattr(m, 'blend_method') and not IS5:
        m.blend_method = 'BLEND'
    m.use_backface_culling = False
    m.diffuse_color = lin4(srgb)[:3] + (alpha,)
    return m


def mat_emission(name, srgb, strength=4.0):
    m, nt, out = new_mat(name)
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = lin4(srgb)
    em.inputs['Strength'].default_value = strength
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    m.diffuse_color = lin4(srgb)
    return m


# ----------------------------------------------------------------------------
# メッシュ
# ----------------------------------------------------------------------------
def bm_new():
    return bmesh.new()


def bm_box(bm, size, center=(0, 0, 0), mat=0):
    res = bmesh.ops.create_cube(bm, size=1.0)
    vs = res['verts']
    for v in vs:
        v.co = Vector((v.co.x * size[0] + center[0], v.co.y * size[1] + center[1], v.co.z * size[2] + center[2]))
    fs = set()
    for v in vs:
        for f in v.link_faces:
            fs.add(f)
    for f in fs:
        f.material_index = mat
    return vs


def bm_cyl(bm, r, h, seg=16, center=(0, 0, 0), mat=0, r2=None, cap=True):
    res = bmesh.ops.create_cone(bm, cap_ends=cap, cap_tris=False, segments=seg, radius1=r,
                                radius2=(r if r2 is None else r2), depth=h)
    vs = res['verts']
    for v in vs:
        v.co += Vector(center)
    fs = set()
    for v in vs:
        for f in v.link_faces:
            fs.add(f)
    for f in fs:
        f.material_index = mat
    return vs


def bm_sphere(bm, r, us=16, vs_=8, center=(0, 0, 0), mat=0):
    res = bmesh.ops.create_uvsphere(bm, u_segments=us, v_segments=vs_, radius=r)
    vs = res['verts']
    for v in vs:
        v.co += Vector(center)
    fs = set()
    for v in vs:
        for f in v.link_faces:
            fs.add(f)
    for f in fs:
        f.material_index = mat
    return vs


def bm_ico(bm, r, sub=2, center=(0, 0, 0), mat=0):
    res = bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r)
    vs = res['verts']
    for v in vs:
        v.co += Vector(center)
    fs = set()
    for v in vs:
        for f in v.link_faces:
            fs.add(f)
    for f in fs:
        f.material_index = mat
    return vs


def uv_box(bm, name, tile=1.0, offset=(0.0, 0.0)):
    """面の向きで XY / XZ / YZ に投影するボックス UV。"""
    layer = bm.loops.layers.uv.get(name) or bm.loops.layers.uv.new(name)
    bm.faces.ensure_lookup_table()
    for f in bm.faces:
        n = f.normal
        ax = max(range(3), key=lambda i: abs(n[i])) if n.length > 1e-9 else 2
        for l in f.loops:
            c = l.vert.co
            if ax == 2:
                u, v = c.x, c.y
            elif ax == 1:
                u, v = c.x, c.z
            else:
                u, v = c.y, c.z
            l[layer].uv = (u / tile + offset[0], v / tile + offset[1])
    return layer


def uv_sphere(bm, name):
    layer = bm.loops.layers.uv.get(name) or bm.loops.layers.uv.new(name)
    for f in bm.faces:
        us = []
        for l in f.loops:
            c = l.vert.co
            us.append(math.atan2(c.y, c.x) / (2 * math.pi) + 0.5)
        # シームをまたぐ面は補正
        if max(us) - min(us) > 0.5:
            us = [u + 1.0 if u < 0.5 else u for u in us]
        for l, u in zip(f.loops, us):
            c = l.vert.co
            r = c.length or 1.0
            v = math.asin(max(-1, min(1, c.z / r))) / math.pi + 0.5
            l[layer].uv = (u, v)
    return layer


def uv_junk(bm, name, seed=0):
    """使われない/ズレた UV（他ソフトから来た lightmap 風）。"""
    layer = bm.loops.layers.uv.get(name) or bm.loops.layers.uv.new(name)
    rs = random.Random(seed)
    bm.faces.ensure_lookup_table()
    for i, f in enumerate(bm.faces):
        ox, oy = (i % 16) / 16.0, ((i // 16) % 16) / 16.0
        for l in f.loops:
            l[layer].uv = (ox + rs.random() * 0.05, oy + rs.random() * 0.05)
    return layer


def finish_mesh(name, bm, mats=()):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    for m in mats:
        if m is not None and m.get('kb_uv'):
            n = m['kb_uv']
            if 'UVMap' in me.uv_layers and n not in me.uv_layers and n != 'UVMap':
                me.uv_layers['UVMap'].name = n
            break
    me.update()
    return me


def set_smooth(me, flag=True):
    me.polygons.foreach_set('use_smooth', [flag] * len(me.polygons))
    me.update()


def obj_new(name, data, col, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), parent=None):
    o = bpy.data.objects.new(name, data)
    o.location = loc
    o.rotation_euler = Euler([math.radians(a) for a in rot], 'XYZ')
    o.scale = scale
    col.objects.link(o)
    if parent is not None:
        o.parent = parent
    return o


def empty_new(name, col, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), display='PLAIN_AXES', size=1.0):
    o = bpy.data.objects.new(name, None)
    o.empty_display_type = display
    o.empty_display_size = size
    o.location = loc
    o.rotation_euler = Euler([math.radians(a) for a in rot], 'XYZ')
    o.scale = scale
    col.objects.link(o)
    return o


# ----------------------------------------------------------------------------
# 登録 (正解表の行)
# ----------------------------------------------------------------------------
def A_img(fname, **kw):
    d = {'type': 'image', 'image': fname}
    d.update(kw)
    return d


def A_col(srgb, **kw):
    d = {'type': 'color', 'rgb': r3(srgb), 'rgb_space': 'srgb'}
    d.update(kw)
    return d


def A_proc(srgb, **kw):
    d = {'type': 'procedural', 'dominant_rgb': r3(srgb), 'rgb_space': 'srgb'}
    d.update(kw)
    return d


def A_trans(alpha, srgb, **kw):
    d = {'type': 'transparent', 'alpha': alpha, 'rgb': r3(srgb), 'rgb_space': 'srgb'}
    d.update(kw)
    return d


def A_alpha(fname, **kw):
    d = {'type': 'alpha_image', 'image': fname}
    d.update(kw)
    return d


def A_emit(srgb, **kw):
    d = {'type': 'emission', 'rgb': r3(srgb), 'rgb_space': 'srgb'}
    d.update(kw)
    return d


def A_none(**kw):
    d = {'type': 'none'}
    d.update(kw)
    return d


def R(obj, technique, export, why, appearance=None, extra=None):
    row = {'obj': obj, 'technique': technique, 'should_export': bool(export), 'why': why,
           'appearance': appearance if appearance is not None else A_none(), 'extra': extra or {}}
    ROWS.append(row)
    return row



# ----------------------------------------------------------------------------
# 測定 (評価後 depsgraph)
# ----------------------------------------------------------------------------
def _world_pts(ob, mw):
    """評価済みオブジェクト ob のワールド座標頂点 (N,3) と頂点数・面数を返す。"""
    if ob.type in GEOM_TYPES:
        me = None
        try:
            me = ob.to_mesh()
        except Exception:
            me = None
        if me is not None:
            n = len(me.vertices)
            npoly = len(me.polygons)
            if n:
                co = np.empty(n * 3, dtype=np.float32)
                me.vertices.foreach_get('co', co)
                co = co.reshape(n, 3).astype(np.float64)
                M = np.array([[mw[i][j] for j in range(4)] for i in range(4)], dtype=np.float64)
                w = np.einsum('nj,ij->ni', co, M[:3, :3]) + M[:3, 3]
                ob.to_mesh_clear()
                return w, n, npoly
            ob.to_mesh_clear()
        return None, 0, 0
    if ob.type == 'CURVES':
        try:
            corners = np.array([tuple(mw @ Vector(c)) for c in ob.bound_box], dtype=np.float64)
            npts = len(ob.data.points)
            return corners, npts, 0
        except Exception:
            return None, 0, 0
    return None, 0, 0


def measure_all():
    """現在の depsgraph から {元オブジェクトのポインタ: 集計} を作る。"""
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    acc = {}
    for inst in dg.object_instances:
        ob = inst.object
        mw = inst.matrix_world.copy()
        if inst.is_instance:
            par = inst.parent
            if par is None:
                continue
            key = par.original.as_pointer()
            kind = 'inst'
        else:
            key = ob.original.as_pointer()
            kind = 'self'
        a = acc.setdefault(key, {'self': None, 'nself': 0, 'npoly': 0, 'inst_pts': [], 'ninst_items': 0, 'vinst': 0,
                                 'origin': Vector(mw.translation) if kind == 'self' else None,
                                 'inst_sources': set()})
        pts, nv, npoly = _world_pts(ob, mw)
        if kind == 'self':
            a['origin'] = Vector(mw.translation)
            if pts is not None and nv > 0:
                a['self'] = pts
                a['nself'] = nv
                a['npoly'] = npoly
        else:
            if pts is not None and nv > 0:
                a['inst_pts'].append(pts)
                a['ninst_items'] += 1
                a['vinst'] += nv
                a['inst_sources'].add(ob.original.name_full)
    return acc


def _bbox(arrs):
    P = np.concatenate(arrs, axis=0)
    mn, mx = P.min(axis=0), P.max(axis=0)
    return (mn + mx) / 2.0, mx - mn


def metrics_for(obj, acc):
    a = acc.get(obj.as_pointer())
    res = {'center': None, 'size': None, 'nverts': 0, 'vinst': 0, 'ninst': 1, 'npoly_self': 0,
           'inst_center': None, 'inst_size': None, 'inst_sources': []}
    if a is None:
        return res
    parts = []
    if a['self'] is not None:
        parts.append(a['self'])
    parts += a['inst_pts']
    if parts:
        c, s = _bbox(parts)
        res['center'], res['size'] = [float(x) for x in c], [float(x) for x in s]
    else:
        o = a['origin'] if a['origin'] is not None else Vector((0, 0, 0))
        res['center'], res['size'] = [float(o[0]), float(o[1]), float(o[2])], [0.0, 0.0, 0.0]
    res['nverts'] = a['nself'] + a['vinst']
    res['vinst'] = a['vinst']
    res['npoly_self'] = a['npoly']
    if a['inst_pts']:
        c, s = _bbox(a['inst_pts'])
        res['inst_center'], res['inst_size'] = [float(x) for x in c], [float(x) for x in s]
        res['ninst'] = a['ninst_items']
        res['inst_sources'] = sorted(a['inst_sources'])
    return res


@contextlib.contextmanager
def all_visible(scene, vl):
    """全オブジェクトを一時的に表示状態にして評価できるようにする (終わったら元に戻す)。"""
    saved_obj = []
    for o in bpy.data.objects:
        if o.library:
            continue
        try:
            eye = o.hide_get(view_layer=vl)
        except Exception:
            eye = None
        saved_obj.append((o, o.hide_viewport, eye))
    saved_col = [(c, c.hide_viewport, c.hide_render) for c in bpy.data.collections if not c.library]
    saved_lc = []

    def walk(lc):
        saved_lc.append((lc, lc.exclude, lc.hide_viewport))
        for ch in lc.children:
            walk(ch)
    for ch in vl.layer_collection.children:
        walk(ch)
    # シーンから辿れないコレクション/オブジェクトを一時的にリンク
    in_scene = set(o.as_pointer() for o in scene.objects)
    reach = set(c.as_pointer() for c in scene.collection.children_recursive)
    tmp_cols, tmp_objs = [], []
    try:
        for lc, ex, hv in saved_lc:
            lc.exclude = False
            lc.hide_viewport = False
        for c, hv, hr in saved_col:
            c.hide_viewport = False
        for o, hv, eye in saved_obj:
            o.hide_viewport = False
            if eye:
                try:
                    o.hide_set(False, view_layer=vl)
                except Exception:
                    pass
        for c in bpy.data.collections:
            if c.as_pointer() not in reach:
                # 他シーンのコレクション、またはどのシーンにも無いライブラリのコレクション
                owner = [s for s in bpy.data.scenes if c.as_pointer() in set(x.as_pointer() for x in s.collection.children_recursive)]
                if owner and owner[0] != scene:
                    continue
                if c.library or not owner:
                    scene.collection.children.link(c)
                    tmp_cols.append(c)
        in_scene = set(o.as_pointer() for o in scene.objects)
        for o in bpy.data.objects:
            if o.as_pointer() not in in_scene:
                # 他シーンにだけある / どこにもリンクされていないオブジェクト
                scene.collection.objects.link(o)
                tmp_objs.append(o)
        # 一時リンクしたコレクションは除外されていない状態で出す
        bpy.context.view_layer.update()
        # depsgraph を作り直した直後は(ファイルから読んだだけのパーティクルは)空になるので、フレームを再設定して評価し直す
        scene.frame_set(scene.frame_current)
        yield
    finally:
        for o in tmp_objs:
            try:
                scene.collection.objects.unlink(o)
            except Exception:
                pass
        for c in tmp_cols:
            try:
                scene.collection.children.unlink(c)
            except Exception:
                pass
        for lc, ex, hv in saved_lc:
            lc.exclude = ex
            lc.hide_viewport = hv
        for c, hv, hr in saved_col:
            c.hide_viewport = hv
        for o, hv, eye in saved_obj:
            o.hide_viewport = hv
            if eye:
                try:
                    o.hide_set(True, view_layer=vl)
                except Exception:
                    pass
        bpy.context.view_layer.update()
        scene.frame_set(scene.frame_current)


# ----------------------------------------------------------------------------
# should_export の規則を状態から計算 (宣言値との突き合わせ用)
# ----------------------------------------------------------------------------
def lc_walk(lc, anc=()):
    yield lc, anc
    for ch in lc.children:
        for x in lc_walk(ch, anc + (lc,)):
            yield x


def rule_export(obj, scene, vl, m):
    """(should_export, 理由) を状態から求める。m は metrics_for の結果。"""
    ptr = obj.as_pointer()
    is_inst_empty = (obj.type == 'EMPTY' and obj.instance_type == 'COLLECTION' and obj.instance_collection is not None)
    if not (obj.type in GEOM_TYPES or obj.type == 'CURVES' or is_inst_empty):
        return False, 'type:%s' % obj.type
    if ptr not in set(o.as_pointer() for o in vl.objects):
        return False, 'not in view layer (other scene / excluded collection)'
    try:
        if not obj.visible_get(view_layer=vl):
            return False, 'hidden in viewport (eye / monitor / collection)'
    except Exception:
        return False, 'visible_get failed'
    if obj.hide_render:
        return False, 'hide_render'
    ok = False
    for lc, anc in lc_walk(vl.layer_collection):
        if any(o.as_pointer() == ptr for o in lc.collection.objects):
            chain = anc + (lc,)
            if any(l.exclude or l.collection.hide_render for l in chain[1:]):
                continue
            ok = True
    if not ok:
        return False, 'all containing collections hidden for render'
    if not obj.visible_camera:
        return False, 'ray visibility: camera off'
    if len(obj.particle_systems) and not obj.show_instancer_for_render:
        return False, 'particle emitter body not rendered'
    if obj.type in ('MESH', 'CURVE', 'SURFACE', 'FONT', 'META'):
        if m['npoly_self'] == 0 and m['ninst'] <= 1 and m['inst_center'] is None:
            return False, 'no renderable faces (edges/verts only or empty curve)'
    if is_inst_empty and m['inst_center'] is None:
        return False, 'instance collection has no geometry'
    return True, 'visible & renderable'


# ----------------------------------------------------------------------------
# テクスチャ生成
# ----------------------------------------------------------------------------
def make_textures():
    S = 256
    mk = lambda rgb, a=None: marker(rgba(rgb, a), (1.0, 0.0, 1.0))
    # 1 PNG 8bit RGB (日本語 + 空白 + 括弧のファイル名)
    save_tex('石畳 texture (1).png', mk(pat_bricks(S, S, C(150, 148, 140), C(110, 108, 102), C(55, 52, 50), 6, 3, 1)), 'RGB', '8')
    # 2 JPEG (木目)
    save_tex('wood.jpg', mk(pat_wood(S, S, C(120, 78, 40), C(175, 125, 72), 2)), 'RGB', '8')
    save_tex('wood_lib.jpg', marker(rgba(pat_wood(S, S, C(70, 85, 60), C(140, 160, 110), 9)), (0.0, 1.0, 1.0)), 'RGB', '8')
    # 3 TGA 32bit
    save_tex('roof_tile.tga', mk(pat_scales(S, S, C(95, 110, 150), C(35, 42, 70), 8)), 'RGBA', '8')
    # 4 TIFF 8bit RGBA
    save_tex('plaster.tif', mk(pat_plaster(S, S, C(238, 228, 205), C(196, 180, 150), 3)), 'RGBA', '8')
    # 5 BMP
    save_tex('stone_step.bmp', mk(pat_dots(S, S, C(172, 172, 178), C(90, 90, 105), 6)), 'RGB', '8')
    # 6 WebP (alpha 付きで保存するが全面不透明)
    save_tex('shoji_paper.webp', mk(pat_plaster(S, S, C(250, 248, 240), C(222, 216, 200), 4)), 'RGBA', '8')
    # 7 EXR (half float、ハイライトは 1.0 超え)
    save_tex('banner_float.exr', mk(pat_stripes(S, S, C(205, 40, 40), C(242, 232, 205), 8, True)), 'RGBA', '16',
             note_text='EXR half float, highlights above 1.0 (linear)')
    # 8 16bit PNG
    save_tex('medallion_16bit.png', mk(pat_rings(S, S, C(212, 172, 62), C(120, 40, 40), 6)), 'RGB', '16')
    # 9 アルファ付き PNG だが全面不透明 ("JPG の代わりに RGBA PNG で書き出されたテクスチャ")
    save_tex('plate_rgba_opaque.png', mk(pat_tartan(S, S, C(30, 90, 60), C(200, 60, 60), C(230, 200, 60))), 'RGBA', '8',
             note_text='RGBA PNG but alpha is 1.0 everywhere (a JPG-like texture saved with an alpha channel)')
    # 10 本当に抜きのある PNG (葉っぱ)
    leaf = pat_plaster(S, S, C(60, 150, 55), C(25, 90, 35), 11)
    save_tex('bush_cutout.png', rgba(leaf, alpha_leaves(S, S, 7)), 'RGBA', '8', note_text='alpha cutout (leaves)')
    leaf2 = pat_plaster(S, S, C(210, 130, 40), C(150, 60, 25), 12)
    save_tex('leaf_cutout.png', rgba(leaf2, alpha_leaves(S, S, 21)), 'RGBA', '8', note_text='alpha cutout (autumn leaves)')
    # 11 空 (JPEG, 横長)
    save_tex('sky_gradient.jpg', rgba(pat_sky(512, 256, C(60, 110, 190), C(250, 212, 170))), 'RGB', '8')
    # 12 Non-Color で使う画像
    save_tex('tile_noncolor.png', mk(pat_checker(S, S, C(200, 60, 60), C(60, 60, 200), 8)), 'RGB', '8')
    # 13 packed にする画像 (ファイル自体は後で textures/ から消す)
    save_tex('packed_wallpaper.png', mk(pat_dots(S, S, C(235, 205, 120), C(120, 40, 90), 5)), 'RGB', '8')
    # 14 矢印 (リファレンス画像 / 非対称壁)
    save_tex('ref_sketch.png', rgba(pat_arrows(S, S, C(230, 225, 210), C(40, 60, 120))), 'RGB', '8')
    # 15 16bit RGBA PNG (旗)
    save_tex('banner_cloth_16bit.png', marker(rgba(pat_arrows(S, S, C(232, 218, 170), C(150, 30, 30))), (0.0, 0.5, 0.0)), 'RGBA', '16')


def tex_mean_srgb(fname):
    """保存したファイルを読み直し、不透明部分の平均色 (sRGB) を返す。"""
    img = bpy.data.images.load(os.path.join(TEXDIR, fname), check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(-1, 4)
    cs = img.colorspace_settings.name
    rgb = px[:, :3]
    if cs != 'sRGB' and 'sRGB' not in cs:
        rgb = np.array([[l2s(c) for c in p] for p in rgb[::16]])
    m = rgb.mean(axis=0)
    bpy.data.images.remove(img)
    return [float(x) for x in m]


# ----------------------------------------------------------------------------
# ジオメトリノード (点にインスタンス)
# ----------------------------------------------------------------------------
def make_gn_instance_posts(src_obj):
    ng = bpy.data.node_groups.new('GN_FencePosts', 'GeometryNodeTree')
    ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gi = ng.nodes.new('NodeGroupInput')
    go = ng.nodes.new('NodeGroupOutput')
    iop = ng.nodes.new('GeometryNodeInstanceOnPoints')
    oi = ng.nodes.new('GeometryNodeObjectInfo')
    oi.inputs['Object'].default_value = src_obj
    oi.inputs['As Instance'].default_value = True
    gi.location, oi.location, iop.location, go.location = (-400, 0), (-400, -200), (-100, 0), (200, 0)
    ng.links.new(gi.outputs[0], iop.inputs['Points'])
    ng.links.new(oi.outputs['Geometry'], iop.inputs['Instance'])
    ng.links.new(iop.outputs['Instances'], go.inputs[0])
    return ng


def fcurves_of(action):
    try:
        return list(action.fcurves)
    except Exception:
        pass
    res = []
    try:
        for layer in action.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    res += list(cb.fcurves)
    except Exception:
        pass
    return res


# ----------------------------------------------------------------------------
# 本体: ステージを組む
# ----------------------------------------------------------------------------
def build(scene, vl):
    root = scene.collection

    def newcol(name, parent=None):
        c = bpy.data.collections.new(name)
        (parent or root).children.link(c)
        return c

    C_main = newcol('Stage_Main')
    C_props = newcol('Kit_Props')
    C_old = newcol('Props_Old_Versions', C_props)
    C_help = newcol('Helpers')
    C_src = newcol('Sources_Excluded')
    C_hrend = newcol('Hidden_Render_Col')
    C_hmon = newcol('Hidden_Monitor_Col')
    C_heye = newcol('Hidden_Eye_Col')
    C_lock = newcol('Locked_Col')
    C_alt = newcol('Alt_Layer_Only')
    C_bkp = newcol('Old_Backup_Excluded')

    # ---------------- ライブラリ (リンク元 .blend) ----------------
    log('library')
    lib_col = bpy.data.collections.new('Lib_Props')
    m_lw = mat_image('Wood', load_img('wood_lib.jpg'), uv='AUTO')            # ライブラリ側の "Wood"
    m_ls = mat_color('Lib_Stone', rgb8(150, 150, 158), 0.8)
    bm = bm_new()
    bm_box(bm, (1.8, 0.5, 0.1), (0, 0, 0.45))
    for sx in (-0.75, 0.75):
        for sy in (-0.18, 0.18):
            bm_box(bm, (0.1, 0.1, 0.4), (sx, sy, 0.2))
    uv_box(bm, 'UVMap', 1.0)
    me = finish_mesh('Lib_Bench', bm, [m_lw])
    lib_bench_src = bpy.data.objects.new('Lib_Bench', me)
    lib_bench_src.location = (5.0, -11.0, 0.0)
    bm = bm_new()
    bm_cyl(bm, 0.25, 0.9, 8, (0, 0, 0.45))
    bm_cyl(bm, 0.45, 0.35, 8, (0, 0, 1.05), r2=0.05)
    uv_box(bm, 'UVMap', 1.0)
    me = finish_mesh('Lib_Lantern', bm, [m_ls])
    lib_lant_src = bpy.data.objects.new('Lib_Lantern', me)
    lib_lant_src.location = (6.6, -11.0, 0.0)
    lib_col.objects.link(lib_bench_src)
    lib_col.objects.link(lib_lant_src)
    lib_col.instance_offset = (5.0, -11.0, 0.0)
    bpy.data.libraries.write(LIBBLEND, {lib_col}, path_remap='NONE', fake_user=False)
    for o in (lib_bench_src, lib_lant_src):
        bpy.data.objects.remove(o)
    bpy.data.collections.remove(lib_col)
    for d in (bpy.data.meshes['Lib_Bench'], bpy.data.meshes['Lib_Lantern']):
        bpy.data.meshes.remove(d)
    for m in (m_lw, m_ls):
        bpy.data.materials.remove(m)
    for im in [i for i in bpy.data.images if i.users == 0]:
        bpy.data.images.remove(im)
    with bpy.data.libraries.load(LIBBLEND, link=True, relative=True) as (src, dst):
        dst.collections = ['Lib_Props']
        dst.objects = ['Lib_Bench']
    L_col = dst.collections[0]
    L_bench = dst.objects[0]
    C_main.objects.link(L_bench)           # ライブラリのオブジェクトを直接シーンに入れる (編集不可)
    L_lant = [o for o in L_col.objects if o.name == 'Lib_Lantern'][0]
    L_bench_col_member = [o for o in L_col.objects if o.name == 'Lib_Bench'][0]

    R(L_bench, 'linked_library_object_direct', True,
      'ライブラリ(lib_assets.blend)からリンクしたオブジェクトを直接シーンに置いた。ローカルの同名 Lib_Bench とは別物。位置はライブラリ側の値 (5,-11,0)',
      A_img('wood_lib.jpg'), {'library': L_bench.library.filepath, 'material_name_note': 'ライブラリ側の材質名は Wood (ローカルの Wood と同名)'})
    R(L_lant, 'linked_library_object_only_in_instanced_collection', False,
      'ライブラリのコレクション Lib_Props の構成物。単体ではシーンに置かれておらず、Empty のコレクションインスタンス経由でのみ現れる',
      A_col(rgb8(150, 150, 158)), {'library': L_lant.library.filepath})

    # ---------------- 材質・テクスチャ ----------------
    log('materials')
    m_stone = mat_image('Stone_Tile', load_img('石畳 texture (1).png'), uv='石畳UV', rough=0.9)
    m_slate = mat_color('Slate_Basin', rgb8(60, 72, 88), 0.8)
    m_water = mat_transparent('Water_Alpha', rgb8(40, 120, 200), 0.35)
    # Wood, Wood.001, ... と同じ材質・同じ画像が重複する (他ソフトからの取り込みで起きる)
    wood_mats = [mat_image('Wood', load_img('wood.jpg'), uv='AUTO', rough=0.8) for _ in range(6)]
    m_roof = mat_image('Roof_Tile', load_img('roof_tile.tga'), uv='AUTO', mapping_scale=(2.0, 2.0, 1.0), rough=0.6)
    m_plaster = mat_image('Plaster_Tif', load_img('plaster.tif'), uv='AUTO', rough=0.9)
    m_red = mat_color('Lacquer_Red', rgb8(200, 32, 30), 0.35)
    m_black = mat_color('Lacquer_Black', rgb8(22, 22, 26), 0.3)
    m_gold = mat_color('Gold_Leaf', rgb8(230, 190, 60), 0.3, 0.9)

    # ================= 地面と池 =================
    log('ground')
    bm = bm_new()
    n, step = 10, 3.6
    V = [[bm.verts.new((-18 + i * step, -18 + j * step, 0.0)) for j in range(n + 1)] for i in range(n + 1)]
    for i in range(n):
        for j in range(n):
            if i in (4, 5) and j in (4, 5):
                continue   # 中央 2x2 マスを抜いて「穴」にする
            bm.faces.new((V[i][j], V[i + 1][j], V[i + 1][j + 1], V[i][j + 1]))
    a = bm.verts.new((-15.3, -14.1, 0.0))
    b = bm.verts.new((-14.6, -14.4, 0.0))
    bm.edges.new((a, b))                  # ばらばらの辺
    bm.verts.new((2.2, 15.7, 0.0))        # ばらばらの頂点
    bm.verts.new((12.4, -9.8, 0.0))
    uv_junk(bm, 'UVMap', 1)               # 1 番目 = 編集アクティブ。使われないズレた UV
    uv_box(bm, '石畳UV', 4.0)             # 2 番目 = レンダーアクティブ (材質も名前で指定)
    me = finish_mesh('Courtyard_Ground', bm, [m_stone])
    me.uv_layers.active_index = 0
    me.uv_layers['石畳UV'].active_render = True
    ground = obj_new('Courtyard_Ground', me, C_main)
    R(ground, 'open_mesh_hole_loose_geometry_two_uv_maps', True,
      '穴の開いた地面(中央の 2x2 マスが無い)。UV マップ 2 枚で、材質は名前付きの 2 枚目を使う。ばらばらの辺 1 本と頂点 3 個を含む',
      A_img('石畳 texture (1).png', uv_map_used='石畳UV'))

    bm = bm_new()
    h, z0, z1 = 3.6, -1.2, 0.0
    bb = [bm.verts.new(p) for p in [(-h, -h, z0), (h, -h, z0), (h, h, z0), (-h, h, z0)]]
    tt = [bm.verts.new(p) for p in [(-h, -h, z1), (h, -h, z1), (h, h, z1), (-h, h, z1)]]
    bm.faces.new((bb[0], bb[3], bb[2], bb[1]))
    bm.faces.new((bb[0], bb[1], tt[1], tt[0]))
    bm.faces.new((bb[1], bb[2], tt[2], tt[1]))
    bm.faces.new((bb[2], bb[3], tt[3], tt[2]))
    bm.faces.new((bb[3], bb[0], tt[0], tt[3]))
    me = finish_mesh('Pond_Basin', bm, [m_slate])
    basin = obj_new('Pond_Basin', me, C_main)
    R(basin, 'open_box_all_normals_flipped', True,
      '上が開いた池の器。法線が全部、池の内側ではなく外側を向いている(裏返し)', A_col(rgb8(60, 72, 88)))

    bm = bm_new()
    w = 3.55
    vs = [bm.verts.new(p) for p in [(-w, -w, -0.3), (w, -w, -0.3), (w, w, -0.3), (-w, w, -0.3)]]
    bm.faces.new(vs)
    me = finish_mesh('Pond_Water', bm, [m_water])
    water = obj_new('Pond_Water', me, C_main)
    R(water, 'transparent_alpha_material', True, '半透明の水面 (Principled の Alpha 0.35, ブレンドモード=BLENDED)',
      A_trans(0.35, rgb8(40, 120, 200)))

    # ================= 橋 (カーブモディファイア) =================
    log('bridge')
    cu = bpy.data.curves.new('Bridge_Path_Curve', 'CURVE')
    cu.dimensions = '3D'
    sp = cu.splines.new('BEZIER')
    sp.bezier_points.add(2)
    for bp, co in zip(sp.bezier_points, [(-6, 0, 0.15), (0, 0, 0.95), (6, 0, 0.15)]):
        bp.co = co
        bp.handle_left_type = 'AUTO'
        bp.handle_right_type = 'AUTO'
    path = obj_new('Guide_Path_Curve', cu, C_main)
    R(path, 'curve_without_bevel_used_as_modifier_target', False,
      '橋のカーブモディファイアが参照するだけの曲線。太さ(ベベル/押し出し)が無いのでビューポートに線で見えるがレンダーには写らない', A_none())
    m_bridge = mat_color('Bridge_Wood', rgb8(110, 70, 40), 0.8)
    bm = bm_new()
    bm_box(bm, (0.46, 1.8, 0.1), (0.23, 0, 0))
    me = finish_mesh('Bridge_Planks', bm, [m_bridge])
    bridge = obj_new('Bridge_Planks_CurveMod', me, C_main)
    md = bridge.modifiers.new('Array', 'ARRAY')
    md.count = 26
    md.use_relative_offset = False
    md.use_constant_offset = True
    md.constant_offset_displace = (0.46, 0, 0)
    md = bridge.modifiers.new('Curve', 'CURVE')
    md.object = path
    md.deform_axis = 'POS_X'
    R(bridge, 'array_plus_curve_modifier', True,
      '板を Array で 26 枚並べ、Curve モディファイアで橋の曲線に沿わせた。素のメッシュ位置(原点付近 x=0..12)と評価後の位置が全く違う',
      A_col(rgb8(110, 70, 40)))

    # ================= あずまや (センチ単位 + 親スケール 0.01) =================
    log('pavilion')
    P_loc = Vector((-10.0, 7.0, 0.0))
    P_rot = 25.0
    proot = empty_new('Pavilion_Root_cm', C_main, loc=tuple(P_loc), rot=(0, 0, P_rot), scale=(0.01, 0.01, 0.01),
                      display='ARROWS', size=100.0)
    R(proot, 'empty_parent_with_scale_0.01', False, '子を cm 単位で作ったときの親 Empty (スケール 0.01)。描画されない', A_none())
    bm = bm_new()
    bm_box(bm, (600, 600, 30), (0, 0, 15))
    uv_box(bm, 'UVMap', 200.0)
    me = finish_mesh('Pavilion_Floor', bm, [wood_mats[0]])
    floor = obj_new('Pavilion_Floor', me, C_main, parent=proot)
    R(floor, 'child_built_in_cm_under_parent_scale_0.01', True,
      'センチ単位(600x600x30)で作った床。親に 0.01 倍がかかるので実寸 6x6x0.3m。材質名 Wood (重複材質の 1 つ目)',
      A_img('wood.jpg'))
    rot_m = Matrix.Rotation(math.radians(P_rot), 4, 'Z')
    for k, (lx, ly) in enumerate([(-2.6, -2.6), (2.6, -2.6), (2.6, 2.6), (-2.6, 2.6)]):
        wp = P_loc + (rot_m @ Vector((lx, ly, 0.3)))
        bm = bm_new()
        bm_cyl(bm, 0.14, 3.0, 12, (0, 0, 1.5))
        uv_box(bm, 'UVMap', 1.0)
        me = finish_mesh('Pavilion_Post', bm, [wood_mats[1 + k]])
        post = obj_new('Pavilion_Post', me, C_main, loc=tuple(wp), rot=(0, 0, P_rot))
        post.parent = proot
        post.matrix_parent_inverse = proot.matrix_basis.inverted()    # Ctrl+P (親の逆行列つき)
        R(post, 'parent_scale_0.01_with_parent_inverse', True,
          '親(スケール 0.01)に Ctrl+P で付けた柱。親の逆行列があるので実寸はそのまま。材質 Wood.00%d (同じ木目の重複材質)' % (k + 1),
          A_img('wood.jpg'))
    bm = bm_new()
    bs = [bm.verts.new(p) for p in [(-380, -380, 330), (380, -380, 330), (380, 380, 330), (-380, 380, 330)]]
    ap = bm.verts.new((0, 0, 470))
    for i in range(4):
        bm.faces.new((bs[i], bs[(i + 1) % 4], ap))
    uv_box(bm, 'UVMap', 150.0)
    me = finish_mesh('Pavilion_Roof', bm, [m_roof])
    roof = obj_new('Pavilion_Roof', me, C_main, parent=proot)
    md = roof.modifiers.new('Solidify', 'SOLIDIFY')
    md.thickness = 12.0
    md.offset = -1.0
    R(roof, 'cm_child_solidify_tga_mapping_node', True,
      '屋根(cm 単位の四角錐、Solidify 12cm)。TGA 画像+Mapping ノードで 2 倍タイリング。Hall の屋根と材質 Roof_Tile を共有',
      A_img('roof_tile.tga', mapping_scale=[2, 2, 1]))
    bm = bm_new()
    bm_box(bm, (6, 6, 80), (-250, -292, 70))
    uv_box(bm, 'UVMap', 40.0)
    me = finish_mesh('Pavilion_Rail', bm, [wood_mats[5]])
    rail = obj_new('Pavilion_Rail_Array', me, C_main, parent=proot)
    md = rail.modifiers.new('Array', 'ARRAY')
    md.count = 11
    md.use_relative_offset = False
    md.use_constant_offset = True
    md.constant_offset_displace = (50, 0, 0)
    R(rail, 'cm_child_array_modifier', True, '手すりの束(cm 単位)。Array で 11 本に増える', A_img('wood.jpg'))

    # ================= 本殿 (メッシュ 0.12m, オブジェクトスケール 100) =================
    log('hall')
    bm = bm_new()
    bm_box(bm, (0.12, 0.09, 0.05), (0, 0, 0.025))
    uv_box(bm, 'UVMap', 0.04)
    me = finish_mesh('Shrine_Hall_Mesh', bm, [m_plaster])
    H_loc, H_rot = Vector((9.0, 8.0, 0.0)), -12.0
    hall = obj_new('Shrine_Hall_x100', me, C_main, loc=tuple(H_loc), rot=(0, 0, H_rot), scale=(100, 100, 100))
    hrot = Matrix.Rotation(math.radians(H_rot), 4, 'Z')
    cutter_loc = H_loc + (hrot @ Vector((0, -4.5, 1.6)))
    bm = bm_new()
    bm_box(bm, (2.4, 2.0, 3.2))
    me = finish_mesh('Door_Cutter_Mesh', bm)
    cutter = obj_new('Door_Cutter', me, C_main, loc=tuple(cutter_loc), rot=(0, 0, H_rot))
    cutter.display_type = 'BOUNDS'
    cutter.hide_render = True
    md = hall.modifiers.new('DoorCut', 'BOOLEAN')
    md.operation = 'DIFFERENCE'
    md.solver = 'EXACT'
    md.object = cutter
    R(cutter, 'boolean_cutter_bounds_display_hide_render', False,
      'Boolean の切り抜き用。ビューポートではバウンズ表示だが hide_render なのでレンダーに写らない', A_none())
    R(hall, 'tiny_mesh_object_scale_100_boolean_tiff', True,
      '頂点が 0.12m しかないメッシュにオブジェクトスケール 100 をかけて 12x9x5m にした本殿。Boolean(Exact)で入口をくり抜き。TIFF 画像',
      A_img('plaster.tif'))
    bm = bm_new()
    vs = bm_cyl(bm, 8.0, 2.6, 6, (0, 0, 0), r2=2.2)
    uv_box(bm, 'UVMap', 3.0)
    me = finish_mesh('Hall_Roof_Hex', bm, [None, m_roof])
    for p in me.polygons:
        p.material_index = 1
    roof2 = obj_new('Hall_Roof_Hex', me, C_main, loc=(9.0, 8.0, 6.3), rot=(0, 0, H_rot))
    R(roof2, 'ngon_hexagon_caps_empty_slot_0', True,
      '六角形(n 角形)の上下面を持つ屋根。材質スロット 0 は空で、面は全部スロット 1 (Roof_Tile)', A_img('roof_tile.tga', mapping_scale=[2, 2, 1]))

    # ================= 鳥居 (共有メッシュ + オブジェクトリンク材質) =================
    log('torii')
    bm = bm_new()
    bm_cyl(bm, 0.35, 4.6, 12, (0, 0, 2.3))
    uv_box(bm, 'UVMap', 2.0)
    me_pil = finish_mesh('Torii_Pillar_Mesh', bm, [m_red])
    pa = obj_new('Torii_Pillar_A', me_pil, C_main, loc=(11.5, -6.5, 0))
    pb = obj_new('Torii_Pillar_B', me_pil, C_main, loc=(11.5, -11.5, 0))
    pc = obj_new('Torii_Pillar_C', me_pil, C_main, loc=(11.5, -15.0, 0))
    pb.material_slots[0].link = 'OBJECT'
    pb.material_slots[0].material = m_black
    pc.material_slots[0].link = 'OBJECT'
    pc.material_slots[0].material = m_gold
    R(pa, 'shared_mesh_data_material', True, '3 本の柱が同じメッシュを共有。これはデータ側の材質 Lacquer_Red を使う', A_col(rgb8(200, 32, 30)))
    R(pb, 'shared_mesh_object_linked_material', True,
      '同じメッシュを共有しているが、スロットが「オブジェクト」リンクで Lacquer_Black が付いている(データ側は Lacquer_Red のまま)',
      A_col(rgb8(22, 22, 26)), {'mesh_data_material': 'Lacquer_Red'})
    R(pc, 'shared_mesh_object_linked_material', True,
      '同じメッシュを共有、スロットがオブジェクトリンクで Gold_Leaf (金属)。データ側は Lacquer_Red',
      A_col(rgb8(230, 190, 60)), {'mesh_data_material': 'Lacquer_Red'})
    bm = bm_new()
    bm_box(bm, (0.4, 6.8, 0.5), (0, 0, 0))
    me = finish_mesh('Torii_Kasagi_Mesh', bm, [m_red, None])
    kasagi = obj_new('Torii_Kasagi', me, C_main, loc=(11.5, -9.0, 4.8))
    kasagi.material_slots[0].link = 'OBJECT'
    kasagi.material_slots[0].material = m_black
    R(kasagi, 'object_linked_material_plus_unused_empty_slot', True,
      '笠木。スロット 0 は「オブジェクト」リンクで Lacquer_Black(データ側は Lacquer_Red)。スロット 1 は空で未使用',
      A_col(rgb8(22, 22, 26)), {'mesh_data_material': 'Lacquer_Red'})

    # ================= 空のドーム (スケール 100, 面が内向き) =================
    log('sky')
    bm = bm_new()
    bm_sphere(bm, 1.0, 32, 16)
    bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
    uv_sphere(bm, 'UVMap')
    m_sky = mat_image('Sky_Emission', load_img('sky_gradient.jpg'), uv='AUTO', emission=True)
    me = finish_mesh('Sky_Dome_Mesh', bm, [m_sky])
    set_smooth(me)
    dome = obj_new('Sky_Dome_x100', me, C_main, scale=(100, 100, 100))
    dome.visible_shadow = False
    R(dome, 'unit_sphere_object_scale_100_inverted_normals_emission_image', True,
      '半径 1 の球にオブジェクトスケール 100 をかけた空のドーム。面は内向き(法線反転)。JPEG をエミッションで貼る。影は落とさない設定',
      A_img('sky_gradient.jpg', emission=True))

    # ================= 日本語・絵文字・特殊文字の名前 =================
    log('names')
    m_moss = mat_color(jp('とても長い名前のついた苔むした古石材の材質'), rgb8(110, 125, 100), 0.9)
    bm = bm_new()
    bm_box(bm, (0.9, 1.8, 0.3), (0.45, 0, 0.15))
    bm_box(bm, (0.35, 0.7, 1.5), (0.175, 0, 1.05))
    bm_box(bm, (1.2, 2.4, 0.4), (0.6, 0, 2.0))
    dele = [f for f in bm.faces if all(abs(v.co.x) < 1e-6 for v in f.verts)]
    bmesh.ops.delete(bm, geom=dele, context='FACES')
    uv_box(bm, 'UVMap', 1.0)
    me = finish_mesh(jp('とても長い名前をもつ石造りの大灯籠の笠石'), bm, [m_moss])
    lan = obj_new(jp('とても長い名前をもつ石造りの大灯籠の笠石'), me, C_main, loc=(-4.0, -8.0, 0.0))
    md = lan.modifiers.new('Mirror', 'MIRROR')
    md.use_axis[0] = True
    md.use_mirror_merge = True
    R(lan, 'long_japanese_name_mirror_modifier_half_model', True,
      '63 バイトいっぱいの長い日本語名(オブジェクト名・メッシュ名・材質名とも)。片側だけ作って Mirror X で左右対称にした石灯籠',
      A_col(rgb8(110, 125, 100)), {'name_bytes_utf8': len(lan.name.encode('utf-8'))})

    m_bark = mat_color('🌸Sakura_Bark🌸', rgb8(95, 65, 45), 0.9)
    bm = bm_new()
    bm_cyl(bm, 0.35, 3.2, 10, (0, 0, 1.6))
    me = finish_mesh('🌸桜の木🌸幹', bm, [m_bark])
    trunk = obj_new('🌸桜の木🌸幹', me, C_main, loc=(-16.0, 12.0, 0.0))
    R(trunk, 'emoji_name', True, '絵文字入りの名前(オブジェクト名・メッシュ名・材質名)', A_col(rgb8(95, 65, 45)))
    m_blossom, nt, out = new_mat('🌸Sakura_Blossom🌸')
    noise = nt.nodes.new('ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = 6.0
    ramp = nt.nodes.new('ShaderNodeValToRGB')
    ramp.color_ramp.elements[0].color = lin4(rgb8(250, 170, 195))
    ramp.color_ramp.elements[1].color = lin4(rgb8(255, 235, 240))
    bsdf = principled(nt)
    nt.links.new(noise.outputs['Fac'], ramp.inputs['Fac'])
    nt.links.new(ramp.outputs['Color'], bsdf.inputs['Base Color'])
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    set_in(bsdf, 'Roughness', 0.7)
    bm = bm_new()
    bm_ico(bm, 1.7, 2, (0, 0, 4.0))
    me = finish_mesh('🌸桜の木🌸花', bm, [m_blossom])
    set_smooth(me)
    blossom = obj_new('🌸桜の木🌸花', me, C_main, loc=(-16.0, 12.0, 0.0))
    R(blossom, 'emoji_name_procedural_noise_colorramp', True, '絵文字入り名。Noise→ColorRamp の手続き材質(ピンク系)',
      A_proc(rgb8(253, 202, 217), method='mean of the two ramp colours'))

    # 記号・スラッシュ・コロン・引用符・角括弧・ドット付き
    m_odd = mat_color('Stone/Moss:Old "v2"', rgb8(90, 110, 90), 0.9)
    bm = bm_new()
    bm_box(bm, (3.0, 0.3, 1.0), (0, 0, 0.5))
    me = finish_mesh('Fence/Panel: "North" [old]', bm, [m_odd])
    odd = obj_new('Fence/Panel: "North" [old].003', me, C_main, loc=(-10.0, -13.0, 0.0))
    R(odd, 'special_characters_in_name', True, '名前にスラッシュ・コロン・引用符・角括弧・".003" を含む(ファイル名やパスに使うと壊れやすい)',
      A_col(rgb8(90, 110, 90)))

    # ================= 階段 (面積0の面・ばらばらの辺と頂点・二重面) =================
    log('steps')
    m_step = mat_image('Step_Stone_BMP', load_img('stone_step.bmp'), uv='AUTO', rough=0.9)
    bm = bm_new()
    bm_box(bm, (4.0, 1.8, 0.3), (0, 0.0, 0.15))
    bm_box(bm, (4.0, 1.2, 0.3), (0, 0.3, 0.45))
    bm_box(bm, (4.0, 0.6, 0.3), (0, 0.6, 0.75))
    v1 = [bm.verts.new((-1.5 + 0.5 * i, -0.5, 0.91)) for i in range(3)]
    bm.faces.new(v1)                                           # 3 点が一直線 = 面積 0
    c1 = bm.verts.new((0.5, -0.5, 0.91))
    c2 = bm.verts.new((0.5, -0.5, 0.91))
    c3 = bm.verts.new((1.0, -0.4, 0.91))
    bm.faces.new((c1, c2, c3))                                 # 2 頂点が同位置 = 面積 0
    q = [bm.verts.new((1.2 + 0.2 * i, 0.2, 0.91)) for i in range(4)]
    bm.faces.new(q)                                            # 4 点一直線の四角形
    for i in range(2):
        bm.edges.new((bm.verts.new((-1.8 + i, -0.8, 0.5)), bm.verts.new((-1.8 + i, -0.8, 0.8))))   # ばらばらの辺
    for i in range(3):
        bm.verts.new((1.5 + 0.1 * i, 0.5, 0.4))                # ばらばらの頂点
    bm.normal_update()
    top = max((f for f in bm.faces if f.normal.z > 0.9), key=lambda f: f.calc_area())
    dup = bmesh.ops.duplicate(bm, geom=[top])                  # 同位置に二重の面
    bmesh.ops.reverse_faces(bm, faces=[g for g in dup['geom'] if isinstance(g, bmesh.types.BMFace)])
    uv_box(bm, 'UVMap', 2.0)
    me = finish_mesh('Stone_Steps_Junk', bm, [m_step])
    steps = obj_new('Stone_Steps_Junk', me, C_main, loc=(0.0, -9.5, 0.0))
    R(steps, 'zero_area_faces_loose_edges_verts_double_face_bmp', True,
      '階段。面積 0 の三角形/四角形 3 枚、ばらばらの辺 2 本と頂点 3 個、同位置の裏向き二重面を含む。BMP 画像', A_img('stone_step.bmp'))

    # ================= n 角形・凹多角形の板 =================
    log('ngons')
    m_med = mat_image('Medallion_16bit', load_img('medallion_16bit.png'), uv='AUTO')
    bm = bm_new()
    bmesh.ops.create_circle(bm, cap_ends=True, cap_tris=False, segments=12, radius=2.5)
    uv_box(bm, 'UVMap', 5.0, (0.5, 0.5))
    me = finish_mesh('Medallion_Ngon', bm, [m_med])
    med = obj_new('Medallion_Ngon', me, C_main, loc=(7.0, -3.0, 0.02))
    R(med, 'single_12gon_face_16bit_png', True, '12 角形の面 1 枚だけの円盤。16bit PNG', A_img('medallion_16bit.png'))
    m_plate = mat_image('Plate_RGBA_Opaque', load_img('plate_rgba_opaque.png'), uv='AUTO')
    bm = bm_new()
    pts = [(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)]
    bm.faces.new([bm.verts.new((x, y, 0)) for x, y in pts])      # L 字の凹多角形 1 枚
    uv_box(bm, 'UVMap', 3.0)
    me = finish_mesh('L_Shaped_Plate', bm, [m_plate])
    lpl = obj_new('L_Shaped_Plate', me, C_main, loc=(-6.0, -4.0, 0.02))
    R(lpl, 'concave_ngon_rgba_png_opaque_alpha', True,
      'L 字(凹)の 6 角形が 1 枚の面。画像は RGBA PNG だがアルファは全面 1.0 (不透明のまま使う)', A_img('plate_rgba_opaque.png'))
    m_star = mat_color('Gold_Star', rgb8(240, 200, 70), 0.3, 0.8)
    bm = bm_new()
    sv = []
    for i in range(10):
        r = 1.8 if i % 2 == 0 else 0.8
        ang = math.pi / 2 + i * math.pi / 5
        sv.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), 0)))
    bm.faces.new(sv)
    me = finish_mesh('Star_Plate', bm, [m_star])
    star = obj_new('Star_Plate', me, C_main, loc=(6.5, -12.0, 0.02))
    R(star, 'concave_star_ngon', True, '10 頂点の星形(凹)の面 1 枚', A_col(rgb8(240, 200, 70)))

    # ================= 障子 (ワイヤーフレームモディファイア) =================
    log('shoji')
    m_shoji = mat_image('Shoji_Paper_WebP', load_img('shoji_paper.webp'), uv='AUTO')
    bm = bm_new()
    sv = [[bm.verts.new((i * 0.5, 0, j * 0.5)) for j in range(6)] for i in range(7)]
    for i in range(6):
        for j in range(5):
            bm.faces.new((sv[i][j], sv[i + 1][j], sv[i + 1][j + 1], sv[i][j + 1]))
    uv_box(bm, 'UVMap', 3.0)
    me = finish_mesh('Shoji_Grid', bm, [m_shoji])
    shoji = obj_new('Shoji_Lattice_Wireframe', me, C_main, loc=(-3.0, 10.0, 0.0), rot=(0, 0, 10))
    md = shoji.modifiers.new('Wireframe', 'WIREFRAME')
    md.thickness = 0.05
    R(shoji, 'wireframe_modifier_webp', True,
      '板ポリを Wireframe モディファイアで格子(障子の桟)にした。素のメッシュは 1 枚の板。WebP 画像', A_img('shoji_paper.webp'))

    # ================= 旗 (アーマチュア + ポーズ) =================
    log('banner')
    m_ban = mat_image('Banner_16bit_RGBA', load_img('banner_cloth_16bit.png'), uv='AUTO')
    bm = bm_new()
    gv = [[bm.verts.new((-0.6 + i * 0.6, 0, j * 0.5)) for j in range(7)] for i in range(3)]
    for i in range(2):
        for j in range(6):
            bm.faces.new((gv[i][j], gv[i + 1][j], gv[i + 1][j + 1], gv[i][j + 1]))
    lay = bm.loops.layers.uv.new('UVMap')
    for f in bm.faces:
        for l in f.loops:
            l[lay].uv = ((l.vert.co.x + 0.6) / 1.2, l.vert.co.z / 3.0)
    me = finish_mesh('Banner_Mesh', bm, [m_ban])
    banner = obj_new('Banner_Cloth', me, C_main, loc=(3.0, 12.0, 0.0))
    for nme in ('B0', 'B1', 'B2'):
        banner.vertex_groups.new(name=nme)
    for v in me.vertices:
        z = v.co.z
        w0 = max(0.0, min(1.0, 1.5 - z / 1.0)) if z < 1.5 else 0.0
        w2 = max(0.0, min(1.0, (z - 1.5) / 1.0)) if z > 1.5 else 0.0
        w1 = max(0.0, 1.0 - w0 - w2)
        for nme, wv in (('B0', w0), ('B1', w1), ('B2', w2)):
            if wv > 0:
                banner.vertex_groups[nme].add([v.index], wv, 'REPLACE')
    arm = bpy.data.armatures.new('Banner_Rig')
    rig = bpy.data.objects.new('Banner_Rig', arm)
    rig.location = (3.0, 12.0, 0.0)
    C_main.objects.link(rig)
    vl.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for k, nme in enumerate(('B0', 'B1', 'B2')):
        eb = arm.edit_bones.new(nme)
        eb.head = (0, 0, k * 1.0)
        eb.tail = (0, 0, (k + 1) * 1.0)
        if k:
            eb.parent = arm.edit_bones['B%d' % (k - 1)]
            eb.use_connect = True
    bpy.ops.object.mode_set(mode='OBJECT')
    rig.pose.bones['B1'].rotation_mode = 'XYZ'
    rig.pose.bones['B1'].rotation_euler = (math.radians(25), 0, 0)
    rig.pose.bones['B2'].rotation_mode = 'XYZ'
    rig.pose.bones['B2'].rotation_euler = (math.radians(30), 0, 0)
    md = banner.modifiers.new('Armature', 'ARMATURE')
    md.object = rig
    R(rig, 'armature_object', False, 'アーマチュアはレンダーに写らない(旗のポーズ用)', A_none())
    R(banner, 'armature_modifier_posed_16bit_rgba_png', True,
      'アーマチュア(3 ボーン)でポーズをつけた旗。評価後は曲がっている。16bit RGBA PNG', A_img('banner_cloth_16bit.png'))

    # ================= 花のつぼみ (シェイプキー + 頂点カラー + 属性) =================
    log('flower')
    m_vc, nt, out = new_mat('Vertex_Color_Petal')
    vcn = nt.nodes.new('ShaderNodeVertexColor')
    vcn.layer_name = 'Col'
    bsdf = principled(nt)
    nt.links.new(vcn.outputs['Color'], bsdf.inputs['Base Color'])
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    bm = bm_new()
    bm_ico(bm, 0.5, 2)
    me = finish_mesh('Flower_Bud_Mesh', bm, [m_vc])
    set_smooth(me)
    flower = obj_new('Flower_Bud_ShapeKeys', me, C_main, loc=(-14.0, -3.0, 0.7))
    flower.shape_key_add(name='Basis')
    sk1 = flower.shape_key_add(name='Bloom')
    sk2 = flower.shape_key_add(name='Wilt')
    for i, v in enumerate(me.vertices):
        sk1.data[i].co = Vector((v.co.x * 1.5, v.co.y * 1.5, v.co.z * 1.7 + 0.2))
        sk2.data[i].co = Vector((v.co.x * 0.8, v.co.y * 0.8, v.co.z - 0.35 * max(0.0, v.co.z + 0.5)))
    sk1.value = 0.65
    sk2.value = 0.30
    ca = me.color_attributes.new('Col', 'FLOAT_COLOR', 'CORNER')
    srgb_sum = np.zeros(3)
    cols = np.zeros((len(me.loops), 4), dtype=np.float32)
    for li, l in enumerate(me.loops):
        z = me.vertices[l.vertex_index].co.z
        t = max(0.0, min(1.0, (z + 0.5) / 1.0))
        srgb = (np.array([255, 110, 160]) * (1 - t) + np.array([255, 238, 242]) * t) / 255.0
        srgb_sum += srgb
        cols[li, :3] = [s2l(c) for c in srgb]
        cols[li, 3] = 1.0
    ca.data.foreach_set('color', cols.ravel())
    vc_mean = (srgb_sum / len(me.loops)).tolist()
    me.color_attributes.new('Col.001', 'BYTE_COLOR', 'CORNER')      # 使われない 2 枚目の頂点カラー
    me.attributes.new('wind_weight', 'FLOAT', 'POINT')               # 材質に関係ないカスタム属性
    R(flower, 'shape_keys_vertex_colors_material_from_attribute', True,
      'シェイプキー(Bloom 0.65 と Wilt 0.30 が効いている)、頂点カラー(材質の Base Color は頂点カラー由来)、使われない 2 枚目の頂点カラーとカスタム属性',
      A_proc(vc_mean, method='mean of the vertex colours (material base colour = Color Attribute "Col")'))

    # ================= 石柱 (カスタム法線) =================
    log('column')
    m_col = mat_color('Stone_Column_Gray', rgb8(160, 160, 165), 0.7)
    bm = bm_new()
    bm_cyl(bm, 0.5, 4.0, 16, (0, 0, 2.0))
    me = finish_mesh('Column_CustomNormals_Mesh', bm, [m_col])
    cn = [Vector(v.co - Vector((0, 0, 2.0))).normalized() for v in me.vertices]
    custom_ok = False
    try:
        me.normals_split_custom_set_from_vertices([tuple(c) for c in cn])
        custom_ok = bool(me.has_custom_normals)
    except Exception as e:
        log('custom normals failed', repr(e))
    set_smooth(me)
    if hasattr(me, 'use_auto_smooth') and BV < (4, 1, 0):
        me.use_auto_smooth = True
    column = obj_new('Column_CustomNormals', me, C_main, loc=(15.5, 3.0, 0.0))
    R(column, 'custom_split_normals', True,
      '石柱。頂点ごとにカスタム法線(球のように放射状)を設定している。has_custom_normals=%s' % custom_ok, A_col(rgb8(160, 160, 165)),
      {'has_custom_normals': custom_ok})

    # ================= アニメーション / 拘束 / ドライバー =================
    log('animation')
    m_gate = mat_color('Gate_Wood', rgb8(150, 100, 60), 0.7)
    bm = bm_new()
    bm_box(bm, (3.0, 0.2, 2.5), (0, 0, 1.25))
    me = finish_mesh('Sliding_Gate_Mesh', bm, [m_gate])
    gate = obj_new('Sliding_Gate_Anim', me, C_main, loc=(0.0, -14.0, 0.0))
    scene.frame_set(1)
    gate.location.x = -2.0
    gate.keyframe_insert('location', index=0, frame=-5)
    gate.location.x = 2.0
    gate.keyframe_insert('location', index=0, frame=19)
    gate.location.x = 0.0                    # ファイルに残る素の値は 0。評価後は現在フレーム 1 での補間値になる
    if gate.animation_data and gate.animation_data.action:
        for fc in fcurves_of(gate.animation_data.action):
            for kp in fc.keyframe_points:
                kp.interpolation = 'LINEAR'
    RAWFIX.append((gate, tuple(gate.location)))
    R(gate, 'keyframed_location', True,
      '門扉。location.x にキーフレーム(f-5=-2, f19=+2, 線形)。開いた現在フレームは 1 なので補間されて評価後 x=-1。保存されている素の x は 0',
      A_col(rgb8(150, 100, 60)))
    anchor = empty_new('Lantern_Anchor', C_help, loc=(3.0, -3.0, 4.0), display='SPHERE', size=0.3)
    R(anchor, 'empty_constraint_and_driver_target', False, 'ランタンの拘束とドライバーの参照先(Empty)', A_none())
    m_lamp = mat_emission('Lantern_Glow', rgb8(255, 160, 40), 6.0)
    bm = bm_new()
    bm_ico(bm, 0.35, 2)
    me = finish_mesh('Floating_Lantern_Mesh', bm, [m_lamp])
    set_smooth(me)
    fl = obj_new('Floating_Lantern_Constraint', me, C_main, loc=(0.5, 0.0, 1.0))
    cons = fl.constraints.new('COPY_LOCATION')
    cons.target = anchor
    cons.use_offset = True
    R(fl, 'copy_location_constraint_emission', True,
      '浮かぶ提灯。素の位置は (0.5,0,1) だが Copy Location(オフセット込み)で Lantern_Anchor(3,-3,4) に張り付く → 評価後 (3.5,-3,5)。エミッション材質',
      A_emit(rgb8(255, 160, 40), strength=6.0), {'raw_location': r3(fl.location)})
    m_drv = mat_color('Driven_Pillar_Blue', rgb8(70, 110, 190), 0.5)
    bm = bm_new()
    bm_box(bm, (0.6, 0.6, 1.0), (0, 0, 0.5))
    me = finish_mesh('Driven_Pillar_Mesh', bm, [m_drv])
    dp = obj_new('Driven_Pillar_Driver', me, C_main, loc=(-7.0, -12.0, 0.0))
    fc = dp.driver_add('location', 2)
    drv = fc.driver
    drv.type = 'SCRIPTED'
    drv.expression = 'h * 0.5'
    var = drv.variables.new()
    var.name = 'h'
    var.type = 'TRANSFORMS'
    var.targets[0].id = anchor
    var.targets[0].transform_type = 'LOC_Z'
    var.targets[0].transform_space = 'WORLD_SPACE'
    RAWFIX.append((dp, tuple(dp.location)))
    R(dp, 'driver_on_location_z', True,
      '柱。location.z にドライバー(式 h*0.5, h = Lantern_Anchor のワールド Z=4) → 評価後 z=2。素の z は 0', A_col(rgb8(70, 110, 190)))

    # ================= インスタンス: パーティクル / GN / コレクション =================
    log('instancing')
    m_grass = mat_color('Meadow_Green', rgb8(70, 150, 55), 0.8)
    bm = bm_new()
    bm_cyl(bm, 0.07, 0.4, 6, (0, 0, 0.2), r2=0.0, cap=False)
    me = finish_mesh('Grass_Tuft_Mesh', bm, [m_grass])
    tuft = obj_new('Grass_Tuft_Src', me, C_src)
    R(tuft, 'particle_instance_source_in_excluded_collection', False,
      '草パーティクルの実体の元。除外コレクションに入れてある(並べる元として隠してある)', A_col(rgb8(70, 150, 55)))
    m_mead = mat_color('Meadow_Base', rgb8(60, 120, 50), 0.9)
    bm = bm_new()
    gv = [bm.verts.new(p) for p in [(-4, -4, 0), (4, -4, 0), (4, 4, 0), (-4, 4, 0)]]
    bm.faces.new(gv)
    me = finish_mesh('Grass_Meadow_Plane', bm, [m_mead])
    meadow = obj_new('Grass_Meadow', me, C_main, loc=(-13.0, -10.0, 0.03))
    meadow.modifiers.new('Grass', 'PARTICLE_SYSTEM')
    ps = meadow.particle_systems[0]
    ps.seed = 3
    st = ps.settings
    st.type = 'EMITTER'
    st.count = 300
    st.frame_start = 1
    st.frame_end = 1
    st.lifetime = 1000
    st.physics_type = 'NO'
    st.render_type = 'OBJECT'
    st.instance_object = tuft
    st.particle_size = 1.0
    st.size_random = 0.4
    st.display_percentage = 100
    R(meadow, 'particle_system_object_instances_emitter_drawn', True,
      '草原。地面の板(エミッタ描画あり)に、パーティクル(オブジェクト複製)で草の房 300 本を生やしている', A_col(rgb8(60, 120, 50)),
      {'appearance_instances': A_col(rgb8(70, 150, 55))})

    m_pet = mat_color('Petal_Pink', rgb8(250, 160, 190), 0.6)
    bm = bm_new()
    pv = [bm.verts.new(p) for p in [(-0.07, -0.05, 0), (0.07, -0.05, 0), (0.07, 0.05, 0), (-0.07, 0.05, 0)]]
    bm.faces.new(pv)
    me = finish_mesh('Petal_Mesh', bm, [m_pet])
    petal = obj_new('Petal_Src', me, C_src)
    R(petal, 'particle_instance_source_in_excluded_collection', False, '花びらパーティクルの実体の元。除外コレクション内', A_col(rgb8(250, 160, 190)))
    bm = bm_new()
    pv = [bm.verts.new(p) for p in [(-1.5, -1.5, 0), (1.5, -1.5, 0), (1.5, 1.5, 0), (-1.5, 1.5, 0)]]
    bm.faces.new(pv)
    me = finish_mesh('Petal_Emitter_Plane', bm)
    pem = obj_new('Petal_Emitter', me, C_main, loc=(-8.0, 2.0, 6.0))
    pem.modifiers.new('Petals', 'PARTICLE_SYSTEM')
    ps = pem.particle_systems[0]
    ps.seed = 5
    st = ps.settings
    st.type = 'EMITTER'
    st.count = 40
    st.frame_start = 1
    st.frame_end = 1
    st.lifetime = 1000
    st.physics_type = 'NO'
    st.render_type = 'OBJECT'
    st.instance_object = petal
    st.particle_size = 1.0
    pem.show_instancer_for_render = False
    pem.show_instancer_for_viewport = False
    R(pem, 'particle_emitter_body_not_rendered_but_instances_visible', False,
      '「エミッタを描画」オフの発生元(板そのものは出さない)。規則どおり false。ただしパーティクルの実体(花びら 40 枚)は画面とレンダーに写る → instance_output に書いた',
      A_none(), {'appearance_instances': A_col(rgb8(250, 160, 190)), 'emitter_body_rendered': False,
                                    'instance_output_visible': True})

    bm = bm_new()
    pv = [bm.verts.new(p) for p in [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)]]
    bm.faces.new(pv)
    me = finish_mesh('Spawn_Volume_Mesh', bm)
    spawn = obj_new('Spawn_Volume_Emitter', me, C_main, loc=(0.0, 0.0, 9.0))
    spawn.modifiers.new('Spawn', 'PARTICLE_SYSTEM')
    st = spawn.particle_systems[0].settings
    st.count = 30
    st.render_type = 'NONE'
    spawn.show_instancer_for_render = False
    spawn.show_instancer_for_viewport = False
    R(spawn, 'particle_emitter_off_and_no_render_type', False,
      'エミッタ描画オフ・粒子の描画方法も「なし」(物理や発生範囲の目印だけ)。何も描画されない', A_none())

    # ---- ジオメトリノード
    m_post = m_red
    bm = bm_new()
    bm_cyl(bm, 0.12, 1.3, 8, (0, 0, 0.65))
    me = finish_mesh('Post_Src_Mesh', bm, [m_post])
    post_src = obj_new('Post_Src_Hidden', me, C_main)
    post_src.hide_set(True, view_layer=vl)
    R(post_src, 'geometry_nodes_instance_source_eye_hidden', False, 'GN の Object Info が参照する柱。目のアイコンで隠してある(並べる元)',
      A_col(rgb8(200, 32, 30)))
    me = bpy.data.meshes.new('Fence_Line_Mesh')
    me.from_pydata([(i * 1.5, 0, 0) for i in range(9)], [(i, i + 1) for i in range(8)], [])
    fence = obj_new('Fence_Posts_GN', me, C_main, loc=(-17.0, -17.0, 0.0))
    ng = make_gn_instance_posts(post_src)
    md = fence.modifiers.new('FencePosts', 'NODES')
    md.node_group = ng
    R(fence, 'geometry_nodes_instance_on_points', True,
      '素のメッシュは 9 頂点の線だけ。ジオメトリノード(点にインスタンス)で柱 9 本を並べる。評価後に柱の形が現れる',
      A_col(rgb8(200, 32, 30)), {'appearance_instances': A_col(rgb8(200, 32, 30))})

    # ---- コレクションインスタンス (ローカル、除外コレクションの中身を並べる)
    toro_col = bpy.data.collections.new('Toro_Set')
    C_src.children.link(toro_col)
    m_toro = mat_color('Toro_Gray', rgb8(170, 170, 160), 0.8)
    for nme, off in (('Toro_A', (0, 0, 0)), ('Toro_B', (1.2, 0, 0)), ('Toro_C', (0.6, 1.0, 0))):
        bm = bm_new()
        bm_cyl(bm, 0.12, 0.6, 8, (0, 0, 0.3))
        bm_box(bm, (0.5, 0.5, 0.15), (0, 0, 0.67))
        me = finish_mesh(nme + '_Mesh', bm, [m_toro])
        o = obj_new(nme, me, toro_col, loc=off)
        R(o, 'member_of_excluded_instanced_collection', False,
          '除外コレクション Toro_Set の中身。Empty のコレクションインスタンス経由でのみ表示される', A_col(rgb8(170, 170, 160)))
    ti1 = empty_new('Toro_Instancer_1', C_main, loc=(7.0, -16.0, 0.0), rot=(0, 0, 0), display='CUBE', size=0.3)
    ti1.instance_type = 'COLLECTION'
    ti1.instance_collection = toro_col
    ti2 = empty_new('Toro_Instancer_2', C_main, loc=(-7.0, -15.0, 0.0), rot=(0, 0, 30), scale=(1.4, 1.4, 1.4), display='CUBE', size=0.3)
    ti2.instance_type = 'COLLECTION'
    ti2.instance_collection = toro_col
    for ti in (ti1, ti2):
        R(ti, 'collection_instance_empty_local_excluded_collection', True,
          '石灯籠 3 基のコレクション(除外コレクション内)を Empty でインスタンスして並べた。Empty 自体は描画されないが、並べた実体は写る',
          A_col(rgb8(170, 170, 160)), {'appearance_instances': A_col(rgb8(170, 170, 160))})

    # ---- コレクションインスタンス (ライブラリのコレクション)
    for nme, loc, rot, sc in (('Props_Instancer_A', (9.0, -3.0, 0.0), (0, 0, 0), 1.0),
                              ('Props_Instancer_B', (13.0, 0.0, 0.0), (0, 0, 40), 1.6)):
        em = empty_new(nme, C_main, loc=loc, rot=rot, scale=(sc, sc, sc), display='CUBE', size=0.3)
        em.instance_type = 'COLLECTION'
        em.instance_collection = L_col
        R(em, 'collection_instance_empty_linked_library_collection', True,
          'ライブラリ(lib_assets.blend)のコレクション Lib_Props(ベンチと灯籠)を Empty でインスタンス。ライブラリ側の材質 Wood は同名のローカル材質とは別物',
          A_img('wood_lib.jpg', note='bench; the lantern is plain grey (150,150,158)'), {'instanced_library_collection': L_col.library.filepath})
    # ローカルに同名のオブジェクト・メッシュ・材質を作る
    bm = bm_new()
    bm_box(bm, (1.8, 0.5, 0.1), (0, 0, 0.45))
    for sx in (-0.75, 0.75):
        for sy in (-0.18, 0.18):
            bm_box(bm, (0.1, 0.1, 0.4), (sx, sy, 0.2))
    uv_box(bm, 'UVMap', 1.0)
    me = finish_mesh('Lib_Bench', bm, [wood_mats[0]])
    lb = obj_new('Lib_Bench', me, C_main, loc=(-8.0, -11.0, 0.0))
    R(lb, 'local_object_same_name_as_linked_object', True,
      'ライブラリ側のオブジェクトと同名(Lib_Bench)のローカルのベンチ。材質もローカルの Wood', A_img('wood.jpg'))

    # ================= カーブ / 文字 / メタボール / ヘアカーブ =================
    log('curves')
    m_rope = mat_color('Rope_Brown', rgb8(150, 120, 70), 0.9)
    cu = bpy.data.curves.new('Rope_Bevel_Curve', 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = 0.05
    cu.bevel_resolution = 4
    sp = cu.splines.new('BEZIER')
    sp.bezier_points.add(2)
    for bp, co in zip(sp.bezier_points, [(11.5, -6.5, 3.9), (11.5, -9.0, 3.2), (11.5, -11.5, 3.9)]):
        bp.co = co
        bp.handle_left_type = 'AUTO'
        bp.handle_right_type = 'AUTO'
    cu.materials.append(m_rope)
    rope = obj_new('Rope_Bevel_Curve', cu, C_main)
    R(rope, 'bezier_curve_with_bevel_depth', True, 'ベベル付きの曲線(しめ縄)。レンダーでは太さのある管になる', A_col(rgb8(150, 120, 70)))

    m_text = mat_color('Sign_Gold', rgb8(235, 195, 70), 0.3, 0.8)
    tc = bpy.data.curves.new('Title_Text_Curve', 'FONT')
    tc.body = 'STAGE'
    tc.size = 1.4
    tc.extrude = 0.12
    tc.align_x = 'CENTER'
    tc.materials.append(m_text)
    text = obj_new(jp('看板テキスト_文字_STAGE'), tc, C_main, loc=(-3.0, 15.5, 3.2), rot=(90, 0, 0))
    R(text, 'font_object_extruded', True, '押し出し付きの文字オブジェクト(本文 STAGE)。メッシュではなく FONT 型', A_col(rgb8(235, 195, 70)))

    mb = bpy.data.metaballs.new('Mist_Meta')
    mb.resolution = 0.15
    mb.render_resolution = 0.15
    for co, rad in (((0, 0, 0), 0.8), ((0.8, 0.2, 0.1), 0.6)):
        el = mb.elements.new()
        el.co = co
        el.radius = rad
    m_mist = mat_color('Mist_Blue', rgb8(200, 222, 236), 0.3)
    mb.materials.append(m_mist)
    meta = obj_new('Mist_Metaball', mb, C_main, loc=(6.0, -6.5, 0.9))
    R(meta, 'metaball', True, 'メタボール(2 要素)。評価するとメッシュになる', A_col(rgb8(200, 222, 236)))

    hc = bpy.data.hair_curves.new('Moss_Hair_Data')
    nstr, npts = 160, 5
    hc.add_curves([npts] * nstr)
    rs = random.Random(11)
    pos = np.zeros((nstr * npts, 3), dtype=np.float32)
    for i in range(nstr):
        bx, by = rs.uniform(-1.0, 1.0), rs.uniform(-1.0, 1.0)
        dx, dy = rs.uniform(-0.1, 0.1), rs.uniform(-0.1, 0.1)
        for j in range(npts):
            pos[i * npts + j] = (bx + dx * j * 0.5, by + dy * j * 0.5, 0.09 * j)
    hc.points.foreach_set('position', pos.ravel())
    m_moss2 = mat_color('Moss_Hair_Green', rgb8(60, 150, 70), 0.9)
    hc.materials.append(m_moss2)
    hair = obj_new('Moss_Hair_Curves', hc, C_main, loc=(-16.0, 3.0, 0.0))
    R(hair, 'curves_object_hair', True, '新しいヘアカーブ(CURVES 型)の苔 160 本。メッシュではない', A_col(rgb8(60, 150, 70)))

    # ================= 手続き材質 / アルファ画像 / 特殊画像 =================
    log('special materials')
    m_brick, nt, out = new_mat('Brick_Procedural')
    bt = nt.nodes.new('ShaderNodeTexBrick')
    bt.inputs['Color1'].default_value = lin4(rgb8(150, 70, 50))
    bt.inputs['Color2'].default_value = lin4(rgb8(120, 50, 35))
    bt.inputs['Mortar'].default_value = lin4(rgb8(200, 200, 190))
    bt.inputs['Scale'].default_value = 8.0
    bsdf = principled(nt)
    nt.links.new(bt.outputs['Color'], bsdf.inputs['Base Color'])
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    bm = bm_new()
    bm_box(bm, (8.0, 0.5, 2.5), (0, 0, 1.25))
    me = finish_mesh('Brick_Wall_Mesh', bm, [m_brick])
    brick = obj_new('Brick_Wall_Procedural', me, C_main, loc=(-13.0, 15.0, 0.0), rot=(0, 0, 5))
    R(brick, 'procedural_brick_texture', True, 'Brick Texture ノードの手続き材質(画像なし)。ほぼ赤茶色のレンガ', A_proc(rgb8(135, 60, 42), method='mean of the two brick colours'))

    m_rock, nt, out = new_mat('Rock_Noise')
    nz = nt.nodes.new('ShaderNodeTexNoise')
    nz.inputs['Scale'].default_value = 5.0
    rp = nt.nodes.new('ShaderNodeValToRGB')
    rp.color_ramp.elements[0].color = lin4(rgb8(110, 100, 90))
    rp.color_ramp.elements[1].color = lin4(rgb8(62, 56, 50))
    bsdf = principled(nt)
    nt.links.new(nz.outputs['Fac'], rp.inputs['Fac'])
    nt.links.new(rp.outputs['Color'], bsdf.inputs['Base Color'])
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    bm = bm_new()
    bm_ico(bm, 1.5, 3)
    me = finish_mesh('Rock_Mesh', bm, [m_rock])
    set_smooth(me)
    rock = obj_new('Procedural_Rock', me, C_main, loc=(16.0, 12.0, 1.0), scale=(1.0, 1.2, 0.8))
    tx = bpy.data.textures.new('RockClouds', 'CLOUDS')
    tx.noise_scale = 0.8
    md = rock.modifiers.new('Displace', 'DISPLACE')
    md.texture = tx
    md.strength = 0.6
    md = rock.modifiers.new('Subsurf', 'SUBSURF')
    md.levels = 1
    md.render_levels = 1
    R(rock, 'displace_subsurf_procedural_noise', True, 'Displace(雲テクスチャ)+Subsurf で形を崩した岩。Noise→ColorRamp の手続き材質(灰褐色)',
      A_proc(rgb8(86, 78, 70), method='mean of the two ramp colours'))

    m_bush = mat_image('Bush_Cutout_MixShader', load_img('bush_cutout.png'), uv='AUTO', mix_cutout=True)
    bm = bm_new()
    for ang in (0, 90):
        q = [bm.verts.new(p) for p in [(-0.9, 0, 0), (0.9, 0, 0), (0.9, 0, 1.8), (-0.9, 0, 1.8)]]
        if ang:
            for v in q:
                v.co = Vector((0, v.co.x, v.co.z))
        bm.faces.new(q)
    lay = bm.loops.layers.uv.new('UVMap')
    for f in bm.faces:
        for l in f.loops:
            c = l.vert.co
            h = c.x if abs(c.x) > 1e-6 else c.y
            l[lay].uv = ((h + 0.9) / 1.8, c.z / 1.8)
    me = finish_mesh('Bush_Cross_Mesh', bm, [m_bush])
    bush = obj_new('Bush_Cutout_Cross', me, C_main, loc=(6.0, -1.5, 0.0))
    R(bush, 'alpha_cutout_png_mix_shader_crossed_planes', True,
      '十字に交差した 2 枚の板。透過 PNG(葉の形に抜き)を Mix Shader(Transparent+Diffuse)で使う', A_alpha('bush_cutout.png'))

    m_leaf = mat_image('Leaf_Cutout_PrincipledAlpha', load_img('leaf_cutout.png'), uv='AUTO', alpha_link=True)
    bm = bm_new()
    q = [bm.verts.new(p) for p in [(-0.8, 0, 0), (0.8, 0, 0), (0.8, 0, 1.6), (-0.8, 0, 1.6)]]
    bm.faces.new(q)
    lay = bm.loops.layers.uv.new('UVMap')
    for f in bm.faces:
        for l in f.loops:
            c = l.vert.co
            l[lay].uv = ((c.x + 0.8) / 1.6, c.z / 1.6)
    me = finish_mesh('Leaf_Card_Mesh', bm, [m_leaf])
    leaf = obj_new('Leaf_Card_PrincipledAlpha', me, C_main, loc=(8.5, -4.5, 0.0), rot=(0, 0, 25))
    R(leaf, 'alpha_cutout_png_principled_alpha', True, '板 1 枚。透過 PNG を Principled の Alpha につないで抜く', A_alpha('leaf_cutout.png'))

    m_exr = mat_image('Banner_EXR', load_img('banner_float.exr'), uv='AUTO')
    bm = bm_new()
    q = [bm.verts.new(p) for p in [(-1.2, 0, 0), (1.2, 0, 0), (1.2, 0, 1.2), (-1.2, 0, 1.2)]]
    bm.faces.new(q)
    lay = bm.loops.layers.uv.new('UVMap')
    for f in bm.faces:
        for l in f.loops:
            c = l.vert.co
            l[lay].uv = ((c.x + 1.2) / 2.4, c.z / 1.2)
    me = finish_mesh('EXR_Banner_Mesh', bm, [m_exr])
    exr = obj_new('EXR_Banner_Plane', me, C_main, loc=(-17.0, -6.5, 0.4), rot=(0, 0, 90))
    R(exr, 'exr_float_texture', True, 'EXR(half float, 1.0 超えを含む)を Base Color に使った板', A_img('banner_float.exr'))

    def crate(nme, loc, mat, size=(1.0, 1.0, 1.0), mesh_name=None, uvtile=1.0, col=None, rot=(0, 0, 0)):
        bm = bm_new()
        bm_box(bm, size, (0, 0, size[2] / 2))
        uv_box(bm, 'UVMap', uvtile)
        me = finish_mesh(mesh_name or (nme + '_Mesh'), bm, [mat] if mat is not None else [])
        o = obj_new(nme, me, col or C_main, loc=loc, rot=rot)
        return o

    img_nc = load_img('tile_noncolor.png', colorspace='Non-Color')
    m_nc = mat_image('NonColor_Tile_Mat', img_nc, uv='AUTO')
    o = crate('NonColor_Tile_Box', (16.5, -2.0, 0.0), m_nc, (1.2, 1.2, 1.2))
    R(o, 'base_color_image_marked_non_color', True,
      'Base Color に使う画像の色空間が Non-Color になっている(Blender の見た目は暗く沈む)。ファイルの画素は赤と青の市松模様',
      A_img('tile_noncolor.png', colorspace='Non-Color'))

    img_miss = bpy.data.images.new('missing_crate.png', 4, 4)
    img_miss.source = 'FILE'
    img_miss.filepath = '//textures/missing_crate.png'
    m_miss = mat_image('Missing_Texture_Mat', img_miss, uv='AUTO')
    o = crate('Missing_Texture_Crate', (16.5, -5.0, 0.0), m_miss, (1.2, 1.2, 1.2))
    R(o, 'image_file_missing', True, '画像ファイルが無い(リンク切れ)材質。Blender ではピンク表示になる。変換側の既定の色に落ちるはず',
      A_img('missing_crate.png', file_missing=True))
    IMGINFO.append({'file': 'missing_crate.png', 'missing': True, 'note': 'path //textures/missing_crate.png does not exist'})

    img_pack = load_img('packed_wallpaper.png')
    m_pack = mat_image('Packed_Wallpaper_Mat', img_pack, uv='AUTO')
    img_pack.pack()
    o = crate('Packed_Wallpaper_Box', (16.5, -8.0, 0.0), m_pack, (1.2, 1.2, 1.2))
    R(o, 'image_packed_in_blend', True, '画像が .blend に埋め込み(Pack)。textures/ には元ファイルが無い(後で消している)。画素は黄地に紫の水玉',
      A_img('packed_wallpaper.png', packed=True))

    img_gen = bpy.data.images.new('UV_Grid_Leftover', 512, 512)
    img_gen.generated_type = 'COLOR_GRID'
    m_gen = mat_image('Generated_Grid_Mat', img_gen, uv='AUTO')
    o = crate('Generated_UVGrid_Box', (16.5, -11.0, 0.0), m_gen, (1.2, 1.2, 1.2))
    gw, gh = img_gen.size
    gpx = np.empty(gw * gh * 4, dtype=np.float32)
    img_gen.pixels.foreach_get(gpx)
    gmean = gpx.reshape(-1, 4)[:, :3].mean(axis=0).tolist()
    R(o, 'generated_image_no_file', True, 'Blender 内部で生成した UV グリッド画像(ファイルは存在しない)。変換器が焼かない限り画素は取り出せない',
      A_proc(gmean, method='mean of the generated COLOR_GRID pixels (sRGB-encoded), no file on disk'), {'generated_image': 'UV_Grid_Leftover'})
    IMGINFO.append({'file': 'UV_Grid_Leftover', 'generated': 'COLOR_GRID', 'note': 'no file on disk'})

    bm = bm_new()
    bm_box(bm, (1.2, 1.2, 1.2), (0, 0, 0.6))
    bm.faces.ensure_lookup_table()
    bmesh.ops.reverse_faces(bm, faces=[bm.faces[i] for i in (0, 2, 4)])      # 6 面のうち 3 面だけ法線を裏返す
    me = finish_mesh('NoMaterial_Crate_Mesh', bm)
    for _ in range(3):
        me.materials.append(None)
    o = obj_new('Crate_NoMaterial_EmptySlots', me, C_main, loc=(16.5, -14.0, 0.0))
    R(o, 'no_material_three_empty_slots_partially_flipped_normals', True, '材質が 1 つも付いていない箱(空のマテリアルスロットが 3 つ)。Blender の既定の灰色で描画される。6 面のうち 3 面の法線が裏返っている', A_none())

    m_bw = mat_color('Barrel_Wood', rgb8(140, 95, 55), 0.8)
    m_bi = mat_color('Barrel_Iron', rgb8(70, 72, 78), 0.4, 0.8)
    bm = bm_new()
    bm_cyl(bm, 0.5, 1.2, 12, (0, 0, 0.6), mat=0)
    for f in bm.faces:
        if abs(f.normal.z) > 0.9:
            f.material_index = 2
    me = finish_mesh('Barrel_Mesh', bm, [m_bw, None, m_bi])
    o = obj_new('Barrel_EmptySlot_Mixed', me, C_main, loc=(16.5, -17.0, 0.0))
    R(o, 'empty_middle_material_slot', True, '材質スロット 3 つのうち真ん中(スロット 1)が空。側面=Barrel_Wood(木)、上下の蓋=Barrel_Iron(鉄)、空スロットを使う面は無い',
      A_col(rgb8(140, 95, 55)), {'appearance_parts': [A_col(rgb8(140, 95, 55), slot=0, faces='side'), A_col(rgb8(70, 72, 78), slot=2, faces='caps')]})

    # ---- 反転スケール / 重複オブジェクト
    m_wall = mat_image('Wall_Arrows', load_img('ref_sketch.png'), uv='AUTO')
    bm = bm_new()
    bm_box(bm, (3.0, 0.4, 2.4), (0, 0, 1.2))
    bm_box(bm, (0.5, 0.9, 2.8), (1.25, 0.25, 1.4))
    uv_box(bm, 'UVMap', 3.0)
    me = finish_mesh('Wall_Section_Mesh', bm, [m_wall])
    wr = obj_new('Wall_Section_Right', me, C_main, loc=(4.0, 17.0, 0.0))
    wl = obj_new('Wall_Section_Left', me, C_main, loc=(-4.0, 17.0, 0.0), scale=(-1, 1, 1))
    R(wr, 'shared_mesh_positive_scale', True, '非対称の壁(右端に出っ張り)。右側用', A_img('ref_sketch.png'))
    R(wl, 'shared_mesh_negative_scale_x', True, '同じメッシュを X スケール -1 で左右反転して置いた壁(法線の向きが反転する)', A_img('ref_sketch.png'))

    m_dup = mat_color('Panel_Red', rgb8(180, 60, 60), 0.6)
    bm = bm_new()
    q = [bm.verts.new(p) for p in [(-1, 0, 0), (1, 0, 0), (1, 0, 1.5), (-1, 0, 1.5)]]
    bm.faces.new(q)
    me = finish_mesh('Dup_Panel_Mesh', bm, [m_dup])
    da = obj_new('Dup_Panel_A', me, C_main, loc=(-9.0, -13.0, 0.0))
    db = obj_new('Dup_Panel_B', me, C_main, loc=(-9.0, -13.0, 0.0))
    R(da, 'two_objects_at_identical_position', True, '全く同じ位置・同じメッシュの板が 2 枚重なっている(1/2)', A_col(rgb8(180, 60, 60)))
    R(db, 'two_objects_at_identical_position', True, '全く同じ位置・同じメッシュの板が 2 枚重なっている(2/2)', A_col(rgb8(180, 60, 60)))

    # ---- 表示色と材質が違う / 古い形式の材質
    m_leg, nt, out = new_mat('Legacy_Viewport_Mismatch')
    b = principled(nt)
    set_in(b, 'Base Color', lin4(rgb8(60, 160, 90)))
    nt.links.new(b.outputs['BSDF'], out.inputs['Surface'])
    m_leg.diffuse_color = lin4(rgb8(230, 50, 50))
    o = crate('Viewport_Color_Mismatch_Box', (-17.0, 10.0, 0.0), m_leg, (1.2, 1.2, 1.2))
    R(o, 'viewport_display_color_differs_from_node_color', True,
      'ノードの Base Color は緑、ビューポート表示色(diffuse_color)は赤。レンダーの色=ノード側の緑', A_col(rgb8(60, 160, 90)))
    m_old = bpy.data.materials.new('Legacy_NoNodes')
    legacy_nonodes = False
    if not IS5:
        if hasattr(m_old, "use_nodes"): m_old.use_nodes = False   # 6.0 で属性ごと削除予定
        m_old.diffuse_color = lin4(rgb8(200, 150, 50))
        legacy_nonodes = True
    else:
        m_old.node_tree.nodes.clear()
        out = m_old.node_tree.nodes.new('ShaderNodeOutputMaterial')
        b = m_old.node_tree.nodes.new('ShaderNodeBsdfPrincipled')
        set_in(b, 'Base Color', lin4(rgb8(200, 150, 50)))
        m_old.node_tree.links.new(b.outputs['BSDF'], out.inputs['Surface'])
        m_old.diffuse_color = lin4(rgb8(200, 150, 50))
        note('Blender 5.x では Material.use_nodes=False が無視される(常にノード材質)ため、"ノード無しの古い材質" は 4.2 でだけ作り、'
             '5.2 では同色の Principled ノード材質で代用した (Legacy_NoNodes_Box)')
    o = crate('Legacy_NoNodes_Box', (-17.0, 13.0, 0.0), m_old, (1.2, 1.2, 1.2))
    R(o, 'legacy_material_without_nodes' if legacy_nonodes else 'legacy_material_replaced_by_principled_in_5x', True,
      ('use_nodes=False の古い材質(diffuse_color だけ)。' if legacy_nonodes else '4.2 ではノード無しの古い材質にする箱。5.x では作れないので同色の Principled で代用。')
      + '色は (200,150,50)', A_col(rgb8(200, 150, 50)), {'legacy_no_node_tree': legacy_nonodes})

    # ---- ガラス・ネオン
    m_glass = mat_transparent('Glass_Alpha', rgb8(200, 230, 255), 0.25)
    bm = bm_new()
    bm_box(bm, (2.0, 0.05, 2.2), (0, 0, 1.1))
    me = finish_mesh('Glass_Panel_Mesh', bm, [m_glass])
    o = obj_new('Glass_Panel', me, C_main, loc=(4.0, -5.5, 0.0))
    R(o, 'transparent_alpha_material', True, '薄い板のガラス(Alpha 0.25)', A_trans(0.25, rgb8(200, 230, 255)))
    bm = bm_new()
    bm_box(bm, (1.2, 1.2, 1.2), (0, 0, 0.6))
    me = finish_mesh('Glass_Case_Mesh', bm, [m_glass])
    o = obj_new('Glass_Case_WireDisplay', me, C_main, loc=(-1.5, 13.0, 0.0))
    o.display_type = 'WIRE'
    R(o, 'display_type_wire_but_renders_solid', True,
      '表示タイプが「ワイヤー」(ビューポートでは枠線)だが、レンダーでは半透明のガラス箱として写る。両方に見えているので true にした(迷うもの)',
      A_trans(0.25, rgb8(200, 230, 255)))
    m_neon = mat_emission('Neon_Emission', rgb8(80, 255, 200), 6.0)
    bm = bm_new()
    q = [bm.verts.new(p) for p in [(-1, 0, 0), (1, 0, 0), (1, 0, 0.5), (-1, 0, 0.5)]]
    bm.faces.new(q)
    me = finish_mesh('Neon_Sign_Mesh', bm, [m_neon])
    o = obj_new('Neon_Sign_Emission', me, C_main, loc=(9.0, 15.0, 4.0))
    R(o, 'emission_shader', True, 'Emission シェーダーだけの看板(水色, 強さ 6)', A_emit(rgb8(80, 255, 200), strength=6.0))

    # ---- ビューポートだけ/レンダーだけの違い、線だけのメッシュ
    me = bpy.data.meshes.new('Wire_Guide_Mesh')
    me.from_pydata([(0, 0, 0), (2, 0, 0), (2, 0, 2), (0, 0, 2)], [(0, 1), (1, 2), (2, 3), (3, 0)], [])
    o = obj_new('Wireframe_Guide_Mesh', me, C_main, loc=(-12.0, 0.0, 0.0))
    R(o, 'edges_only_mesh', False, '面が無く辺だけのメッシュ。ビューポートに線で見えるがレンダーには何も写らない', A_none())

    # ---- モディファイアが両方で無効 / せん断(親の不均一スケール) / UV 無し
    m_dis = mat_color('Disabled_Array_Gray', rgb8(150, 150, 150), 0.7)
    bm = bm_new()
    bm_box(bm, (0.8, 0.8, 0.8), (0, 0, 0.4))
    me = finish_mesh('Disabled_Array_Mesh', bm, [m_dis])
    o = obj_new('Disabled_Array_Box', me, C_main, loc=(-17.0, 7.0, 0.0))
    md = o.modifiers.new('BigArray', 'ARRAY')
    md.count = 50
    md.relative_offset_displace = (1.5, 0, 0)
    md.show_viewport = False
    md.show_render = False
    R(o, 'array_modifier_disabled_in_viewport_and_render', True,
      'Array モディファイア(50 個)はビューポートでもレンダーでも無効。評価後は箱 1 個だけ(適用してはいけない)', A_col(rgb8(150, 150, 150)))
    shp = empty_new('Shear_Parent_Empty', C_main, loc=(-5.5, 2.5, 0.0), scale=(3.0, 1.0, 1.0), display='CUBE', size=0.5)
    R(shp, 'empty_parent_non_uniform_scale', False, '不均一スケール(3,1,1)の親 Empty。描画されない', A_none())
    m_shear = mat_color('Shear_Orange', rgb8(200, 120, 40), 0.6)
    bm = bm_new()
    bm_box(bm, (0.6, 0.6, 1.2), (0, 0, 0.6))
    me = finish_mesh('Shear_Child_Mesh', bm, [m_shear])
    o = obj_new('Shear_Child_Rotated45', me, C_main, loc=(0.0, 0.0, 0.0), rot=(0, 0, 45), parent=shp)
    R(o, 'child_rotated_under_non_uniform_parent_scale_shear', True,
      '不均一スケール(3,1,1)の親の下で 45 度回した箱。ワールド行列にせん断が入り、TRS に分解できない(菱形に歪む)',
      A_col(rgb8(200, 120, 40)))
    m_nouv = mat_image('NoUV_Wood', load_img('wood.jpg'), uv=None)
    bm = bm_new()
    bm_box(bm, (1.0, 1.0, 1.0), (0, 0, 0.5))
    me = finish_mesh('NoUV_Mesh', bm, [m_nouv])
    o = obj_new('NoUV_Image_Box', me, C_main, loc=(-12.5, 2.0, 0.0))
    R(o, 'image_material_on_mesh_without_uv', True,
      'UV マップが 1 枚も無いメッシュに画像材質(wood.jpg)を付けた。Blender は UV (0,0) の 1 画素の色で塗るので単色に見える(変換側が UV 無しで落ちないか)',
      A_img('wood.jpg', no_uv_map=True))

    # ================= 遠くの物 =================
    log('far')
    m_white = mat_color('Lighthouse_White', rgb8(240, 240, 235), 0.6)
    bm = bm_new()
    bm_cyl(bm, 4.0, 40.0, 16, (0, 0, 20.0), r2=3.0)
    bm_cyl(bm, 5.0, 8.0, 16, (0, 0, 44.0), r2=0.0, mat=0)
    me = finish_mesh('Lighthouse_Mesh', bm, [m_white])
    o = obj_new('Lighthouse_1km', me, C_main, loc=(1000.0, 300.0, 0.0))
    R(o, 'object_1km_from_origin', True, '原点から約 1 km (1000,300,0) 離れた灯台', A_col(rgb8(240, 240, 235)))
    m_mtn = mat_color('Mountain_Brown', rgb8(110, 95, 80), 0.9)
    bm = bm_new()
    bm_cyl(bm, 150.0, 180.0, 12, (-800.0, 900.0, 90.0), r2=0.0)
    me = finish_mesh('Mountain_Mesh', bm, [m_mtn])
    o = obj_new('Mountain_FarOffset_Geometry', me, C_main)
    R(o, 'origin_at_zero_geometry_far_away', True, 'オブジェクトの原点は (0,0,0) のままで、頂点だけが約 1.2 km 離れた場所(-800,900)にある山',
      A_col(rgb8(110, 95, 80)))

    # ================= 表示・非表示・除外の色々 =================
    log('visibility')
    m_gray = mat_color('Crate_Gray', rgb8(150, 150, 150), 0.7)
    m_blue = mat_color('Crate_Blue', rgb8(90, 120, 200), 0.7)

    def vcrate(nme, loc, col, why, tech, export, mat=None, **kw):
        o = crate(nme, loc, mat or m_gray, (0.8, 0.8, 0.8), col=col)
        R(o, tech, export, why, A_col(rgb8(90, 120, 200)) if mat is m_blue else A_col(rgb8(150, 150, 150)))
        return o
    c1 = vcrate('Hidden_Eye_Crate', (-17.0, 17.0, 0.0), C_main, '目のアイコンで隠してある', 'hide_set_eye', False)
    c1.hide_set(True, view_layer=vl)
    c2 = vcrate('Hidden_Monitor_Crate', (-15.5, 17.0, 0.0), C_main, 'モニターのアイコン(ビューポートで無効)で隠してある', 'hide_viewport_monitor', False)
    c2.hide_viewport = True
    c3 = vcrate('Hidden_Render_Crate', (-14.0, 17.0, 0.0), C_main, 'カメラのアイコン(レンダーで無効)で隠してある。ビューポートには見える', 'hide_render_camera_icon', False)
    c3.hide_render = True
    c4 = vcrate('Camera_Invisible_Blocker', (-12.5, 17.0, 0.0), C_main,
                'レイの可視性「カメラ」がオフ(影だけ落とす遮蔽物)。ビューポートには見えるがカメラには写らない', 'ray_visibility_camera_off', False)
    c4.visible_camera = False
    c5 = vcrate('Excluded_Statue', (-11.0, 17.0, 0.0), C_bkp, '除外コレクション Old_Backup_Excluded の中', 'excluded_collection', False)
    c6 = vcrate('Old_Lantern_v1', (-9.5, 17.0, 0.0), C_old, '除外された入れ子のコレクション Props_Old_Versions の中', 'nested_excluded_collection', False)
    c7 = vcrate('Layer_Specific_Statue', (-8.0, 17.0, 0.0), C_alt, 'ビューレイヤー ViewLayer では除外、別のビューレイヤー AltLayer では表示されるコレクションの中', 'excluded_in_active_view_layer_only', False)
    c8 = vcrate('Hidden_Collection_Render_Item', (-6.5, 17.0, 0.0), C_hrend, 'コレクションの「レンダーで無効」(カメラのアイコン)がオフのコレクションの中', 'collection_hide_render', False)
    c9 = vcrate('Hidden_Collection_Monitor_Item', (-5.0, 17.0, 0.0), C_hmon, 'コレクションの「ビューポートで無効」(モニター)がオンのコレクションの中', 'collection_hide_viewport', False)
    c10 = vcrate('Hidden_Collection_Eye_Item', (-3.5, 17.0, 0.0), C_heye, 'ビューレイヤー側でコレクションを目のアイコンで隠している', 'layer_collection_hidden_eye', False)
    c11 = vcrate('Locked_Visible_Crate', (-2.0, 19.0, 0.0), C_main, '選択不可(hide_select)にしてあるだけで、表示もレンダーもされる(ひっかけ)', 'hide_select_only', True, m_blue)
    c11.hide_select = True
    c12 = vcrate('Locked_Collection_Crate', (-0.5, 19.0, 0.0), C_lock, '選択不可のコレクション(hide_select)の中。表示もレンダーもされる(ひっかけ)', 'collection_hide_select_only', True, m_blue)
    c13 = vcrate('Dual_Collection_Post', (1.0, 19.0, 0.0), C_main,
                 '「レンダーで無効」のコレクションと表示されるコレクションの両方に入っている。片方で表示されるので写る(迷うもの)', 'object_in_two_collections_one_hidden', True, m_blue)
    C_hrend.objects.link(c13)
    hp = empty_new('Hidden_Parent_Empty', C_main, loc=(2.5, 19.0, 0.0), display='PLAIN_AXES', size=0.5)
    hp.hide_set(True, view_layer=vl)
    R(hp, 'hidden_parent_empty', False, '目で隠した親 Empty(Empty は描画されない)', A_none())
    bm = bm_new()
    bm_box(bm, (0.8, 0.8, 0.8), (0, 0, 0.4))
    me = finish_mesh('Child_Of_Hidden_Parent_Mesh', bm, [m_blue])
    ch = obj_new('Child_Of_Hidden_Parent', me, C_main, loc=(0.5, 0.0, 0.0), parent=hp)
    R(ch, 'child_of_hidden_parent', True, '親 Empty を隠しても子の表示は変わらない(隠す設定は子に伝わらない)ので写る(ひっかけ)。ワールド位置 = 親(2.5,19,0)+(0.5,0,0)',
      A_col(rgb8(90, 120, 200)))
    # 別シーン
    scene_b = bpy.data.scenes.new('Backstage_Scene_B')
    bm = bm_new()
    bm_box(bm, (1.0, 1.0, 2.0), (0, 0, 1.0))
    me = finish_mesh('Backstage_Statue_Mesh', bm, [m_gray])
    bs = obj_new('Backstage_Statue', me, scene_b.collection, loc=(30.0, 30.0, 0.0))
    R(bs, 'object_only_in_other_scene', False, '別のシーン Backstage_Scene_B にしか無い', A_col(rgb8(150, 150, 150)))
    bm = bm_new()
    bm_ico(bm, 0.8, 2)
    me = finish_mesh('Both_Scenes_Rock_Mesh', bm, [m_gray])
    br = obj_new('Both_Scenes_Rock', me, C_main, loc=(-17.5, 19.0, 0.8))
    scene_b.collection.objects.link(br)
    R(br, 'object_in_two_scenes', True, '開いたシーン Stage と別シーン Backstage_Scene_B の両方に入っている。開いたシーンに見えているので写る', A_col(rgb8(150, 150, 150)))

    # 古い版(ネストの除外コレクション内)
    # ================= ヘルパー: 光・カメラ・プローブ・画像 Empty =================
    log('helpers')
    sun = bpy.data.objects.new('Sun_Key', bpy.data.lights.new('Sun_Key', 'SUN'))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(35))
    C_help.objects.link(sun)
    R(sun, 'sun_light', False, 'ライト', A_none())
    for nme, loc in (('Lantern_Point_L', (3.5, -3.0, 5.0)), ('Lantern_Point_R', (-4.0, -8.0, 3.0))):
        lt = bpy.data.objects.new(nme, bpy.data.lights.new(nme, 'POINT'))
        lt.data.energy = 500.0
        lt.data.color = (1.0, 0.7, 0.4)
        lt.location = loc
        C_help.objects.link(lt)
        R(lt, 'point_light', False, 'ライト', A_none())
    ar = bpy.data.objects.new('Area_Fill', bpy.data.lights.new('Area_Fill', 'AREA'))
    ar.data.energy = 300.0
    ar.data.size = 8.0
    ar.location = (0.0, -20.0, 12.0)
    ar.rotation_euler = (math.radians(60), 0, 0)
    C_help.objects.link(ar)
    R(ar, 'area_light', False, 'ライト', A_none())
    tgt = empty_new('Camera_Target', C_help, loc=(0.0, 1.0, 2.0), display='PLAIN_AXES', size=0.5)
    R(tgt, 'empty_track_target', False, 'カメラの Track To の向け先', A_none())
    cam = bpy.data.objects.new('Main_Camera', bpy.data.cameras.new('Main_Camera'))
    cam.data.lens = 24.0
    cam.data.clip_start = 0.1
    cam.data.clip_end = 1500.0
    cam.location = (0.0, -33.0, 17.0)
    tc = cam.constraints.new('TRACK_TO')
    tc.target = tgt
    tc.track_axis = 'TRACK_NEGATIVE_Z'
    tc.up_axis = 'UP_Y'
    C_help.objects.link(cam)
    scene.camera = cam
    R(cam, 'camera_with_track_to', False, 'カメラ', A_none())
    cam2 = bpy.data.objects.new('Alt_Camera', bpy.data.cameras.new('Alt_Camera'))
    cam2.location = (20.0, -20.0, 10.0)
    cam2.rotation_euler = (math.radians(70), 0, math.radians(35))
    C_help.objects.link(cam2)
    R(cam2, 'camera', False, 'カメラ(使われていない 2 台目)', A_none())
    try:
        lp = bpy.data.lightprobes.new('Reflection_Probe', 'SPHERE')
        probe = bpy.data.objects.new('Reflection_Probe', lp)
        probe.location = (0.0, 0.0, 3.0)
        C_help.objects.link(probe)
        R(probe, 'light_probe_sphere', False, 'ライトプローブ(反射)。描画されない', A_none())
    except Exception as e:
        log('lightprobe failed', repr(e))
    ref = bpy.data.objects.new('Ref_Image_Empty', None)
    ref.empty_display_type = 'IMAGE'
    ref.data = load_img('ref_sketch.png')
    ref.empty_display_size = 4.0
    ref.location = (0.0, 20.0, 3.0)
    ref.rotation_euler = (math.radians(90), 0, 0)
    C_help.objects.link(ref)
    R(ref, 'empty_with_reference_image', False, '参照画像を表示するだけの Empty(ビューポートにだけ見える、レンダーには写らない)', A_none())
    # 画像 Empty はこの画像を使うが、他の材質でも使うので画像一覧には既出

    # ================= 世界・レンダー設定 =================
    world = bpy.data.worlds.new('Sky_World')
    if world.node_tree is None:
        if hasattr(world, "use_nodes"): world.use_nodes = True   # 6.0 で属性ごと削除予定
    bgn = world.node_tree.nodes.get('Background')
    if bgn is not None:
        bgn.inputs['Color'].default_value = (0.45, 0.58, 0.78, 1.0)
        bgn.inputs['Strength'].default_value = 0.9
    scene.world = world
    scene.render.resolution_x = 960
    scene.render.resolution_y = 540
    scene.render.resolution_percentage = 100
    eng_items = [e.identifier for e in scene.render.bl_rna.properties['engine'].enum_items]
    scene.render.engine = 'BLENDER_EEVEE' if 'BLENDER_EEVEE' in eng_items else 'BLENDER_EEVEE_NEXT'
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.frame_start = 1
    scene.frame_end = 25
    scene.frame_current = FRAME_NOW

    # ビューレイヤー・コレクションのフラグ
    lc = vl.layer_collection
    lc.children['Sources_Excluded'].exclude = True
    lc.children['Old_Backup_Excluded'].exclude = True
    lc.children['Kit_Props'].children['Props_Old_Versions'].exclude = True
    lc.children['Alt_Layer_Only'].exclude = True
    lc.children['Hidden_Eye_Col'].hide_viewport = True
    C_hrend.hide_render = True
    C_hmon.hide_viewport = True
    C_lock.hide_select = True
    alt = scene.view_layers.new('AltLayer')
    alt.layer_collection.children['Helpers'].exclude = True
    return dict(C_main=C_main, C_help=C_help, L_col=L_col)


# ----------------------------------------------------------------------------
# 測定 + 規則の計算 (make と verify で同じ関数を使う)
# ----------------------------------------------------------------------------
def collect(scene, vl):
    """全オブジェクトの評価後メトリクスと、状態から求めた should_export を返す。"""
    metrics = {}
    with all_visible(scene, vl):
        acc = measure_all()
        for o in bpy.data.objects:
            m = metrics_for(o, acc)
            if m['center'] is None:
                # depsgraph に載らなかった (どのシーンにも無い) もの。素の行列とメッシュから概算する
                mw = o.matrix_world
                m['center'] = [float(mw.translation[0]), float(mw.translation[1]), float(mw.translation[2])]
                m['size'] = [0.0, 0.0, 0.0]
                m['unevaluated'] = True
            metrics[o.name_full] = m
    rules = {}
    for o in bpy.data.objects:
        rules[o.name_full] = rule_export(o, scene, vl, metrics[o.name_full])
    return metrics, rules


def images_state():
    res = []
    for im in bpy.data.images:
        if im.name in ('Render Result', 'Viewer Node'):
            continue
        ap = bpy.path.abspath(im.filepath) if im.filepath else ''
        res.append({'name': im.name, 'filepath': im.filepath, 'source': im.source,
                    'packed': bool(im.packed_file), 'colorspace': im.colorspace_settings.name,
                    'file_exists': bool(ap and os.path.exists(ap)),
                    'size': [int(im.size[0]), int(im.size[1])] if not im.packed_file or True else None})
    return res


EXPECT = {
    # name_full: (center, tol) -- 設計意図から手計算した値 (測定との突き合わせ用)
    'Floating_Lantern_Constraint': ((3.5, -3.0, 5.0), 0.02),
    'Driven_Pillar_Driver': ((-7.0, -12.0, 2.5), 0.02),
    'Sliding_Gate_Anim': ((-1.0, -14.0, 1.25), 0.05),
    'Lighthouse_1km': ((1000.0, 300.0, 24.0), 0.05),
    'Mountain_FarOffset_Geometry': ((-800.0, 900.0, 90.0), 0.05),
    'Courtyard_Ground': ((0.0, 0.0, 0.0), 0.02),
    'Pavilion_Floor': ((-10.0, 7.0, 0.15), 0.02),
    'Child_Of_Hidden_Parent': ((3.0, 19.0, 0.4), 0.02),
    'Fence_Posts_GN': ((-11.0, -17.0, 0.65), 0.05),
}


def check_expect(metrics):
    bad = []
    for k, (c, tol) in EXPECT.items():
        m = metrics.get(k)
        if m is None:
            bad.append('missing ' + k)
            continue
        if any(abs(m['center'][i] - c[i]) > tol for i in range(3)):
            bad.append('%s center %s expected %s' % (k, r3(m['center']), c))
    return bad


def row_json(o, row_decl, m, rule_state):
    d = {'name': o.name, 'type': o.type, 'technique': row_decl['technique'],
         'should_export': row_decl['should_export'], 'why': row_decl['why'],
         'appearance': row_decl['appearance'],
         'world_bbox_center': r3(m['center']), 'world_bbox_size': r3(m['size']),
         'approx_vertex_count': int(m['nverts']),
         'instances': int(m['ninst']) if m['inst_center'] is not None else 1}
    if o.library:
        d['library'] = o.library.filepath
    d['parent'] = o.parent.name if o.parent else None
    d['collections'] = sorted(c.name for c in o.users_collection)
    d['scenes'] = sorted(s.name for s in o.users_scene)
    if m['inst_center'] is not None:
        d['instance_output'] = {'count': int(m['ninst']), 'source_objects': m['inst_sources'],
                                'world_bbox_center': r3(m['inst_center']), 'world_bbox_size': r3(m['inst_size']),
                                'vertex_count': int(m['vinst'])}
    d.update(row_decl['extra'])
    if m.get('unevaluated'):
        d['bbox_note'] = 'object is in no scene/view layer; bbox is approximate (origin only)'
    return d


def write_manifest(scene, vl, metrics, rules):
    objs = []
    declared = {}
    for row in ROWS:
        declared[row['obj'].name_full] = row
    missing = [o.name_full for o in bpy.data.objects if o.name_full not in declared]
    if missing:
        log('WARNING objects without a manifest row:', missing)
        for o in bpy.data.objects:
            if o.name_full not in declared:
                R(o, 'undeclared', False, 'undeclared', A_none())
        declared = {r['obj'].name_full: r for r in ROWS}
    mism = []
    for o in bpy.data.objects:
        row = declared[o.name_full]
        m = metrics[o.name_full]
        derived, why = rules[o.name_full]
        if derived != row['should_export']:
            mism.append('%s declared=%s derived=%s (%s)' % (o.name_full, row['should_export'], derived, why))
        objs.append(row_json(o, row, m, (derived, why)))
    objs.sort(key=lambda d: (d['name'], d.get('library') or ''))
    man = {
        'stage': STAGE_KEY,
        'title': 'Kitbash courtyard (他ソフト素材の寄せ集め風の複雑なステージ)',
        'blender_version': bpy.app.version_string,
        'active_scene': scene.name,
        'active_view_layer': vl.name,
        'frame_current': scene.frame_current,
        'scenes': [s.name for s in bpy.data.scenes],
        'view_layers': [v.name for v in scene.view_layers],
        'libraries': [{'filepath': l.filepath, 'name': l.name} for l in bpy.data.libraries],
        'objects': objs,
        'images_in_blend': images_state(),
        'image_files': IMGINFO,
        'notes': NOTES,
    }
    with open(MANIFEST, 'w', encoding='utf-8') as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    return man, mism


def main_make():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    if os.path.isdir(TEXDIR):
        shutil.rmtree(TEXDIR)
    for f in (BLEND, LIBBLEND, MANIFEST):
        if os.path.exists(f):
            os.remove(f)
    scene = bpy.context.scene
    scene.name = SCENE_NAME
    vl = scene.view_layers[0]
    vl.name = VL_NAME
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
        for d in list(coll):
            coll.remove(d)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND)      # 相対パスの基準を決めるため、先に保存しておく
    log('textures')
    make_textures()
    build(scene, vl)
    if _TMP_SCENE is not None:
        bpy.data.scenes.remove(_TMP_SCENE)
    # 共通の注記
    note('評価後の位置: world_bbox_* は全オブジェクトを一時的に表示状態にして depsgraph (ビューポート評価) から実測した。'
         'モディファイア・拘束・アニメーション(フレーム %d)・ドライバー・パーティクル・ジオメトリノード込み。bbox は頂点座標の最小/最大 (回転した物は軸平行の外接箱)' % FRAME_NOW)
    note('approx_vertex_count は評価後メッシュの頂点数。インスタンスを出す行は「自身の評価後頂点 + 全インスタンスの頂点の合計」(ばらばらの頂点も数える)')
    note('instances: パーティクル/ジオメトリノード/コレクションインスタンス Empty が生む「実体(ジオメトリを持つ)」の数。普通のオブジェクトは 1。'
         'コレクションインスタンスは「Empty 1 個あたりの、コレクション内のジオメトリを持つオブジェクト数」。実体側の bbox/頂点は instance_output に別記した')
    note('should_export の規則: 開いたシーン(%s)・ビューレイヤー(%s)で、ビューポートに見えていて(目・モニター・コレクションの表示/除外)、'
         'レンダーにも写る(hide_render・コレクションのレンダー無効・レイの可視性カメラ)ジオメトリを持つもの。ライト/カメラ/Empty/アーマチュア/プローブは false。'
         'Empty のコレクションインスタンスは「並べた実体が写るなら true」' % (SCENE_NAME, VL_NAME))
    note('迷うものの判断: ①表示タイプ「ワイヤー」(Glass_Case_WireDisplay)はレンダーに写るので true。'
         '②Petal_Emitter(エミッタ描画オフだが粒子実体は写る)は規則どおり行は false、実体は instance_output(visible)に分けて記録した。'
         '③2 つのコレクション(片方はレンダー無効)に入った Dual_Collection_Post は表示される側があるので true。'
         '④頂点が 1 個も面にならない物(Wireframe_Guide_Mesh、Guide_Path_Curve)は「画面に線で見えるがレンダーに写らない」ので false。'
         '⑤Lib_Bench(ライブラリ側)は単独でもシーンに置いてあるので true、Lib_Lantern(ライブラリ側)は Empty 経由でのみ現れるので false')
    note('同名オブジェクト: Lib_Bench はローカルとライブラリ側(lib_assets.blend)の 2 つ、材質 Wood もローカルとライブラリ側の 2 つがある。manifest ではライブラリ側の行に "library" を付けた')
    note('ライブラリ: lib_assets.blend を kitbash.blend と同じフォルダに置き、相対パス //lib_assets.blend でリンクしている。kitbash.blend 単体をコピーするとリンク切れになる')
    note('透過 PNG 2 種: bush_cutout.png=Mix Shader(Transparent+Diffuse)、leaf_cutout.png=Principled の Alpha。plate_rgba_opaque.png は RGBA だがアルファは 1.0 のまま使う(不透明が正しい)')
    note('未作成: Grease Pencil(版ごとに API が違い、両版で同じにならないため)、ライブラリオーバーライド、Cycles 固有設定、Volume、ポイントクラウドは今回入れていない')
    note('素の値と評価後の値: Floating_Lantern_Constraint は拘束で動くので、素の location (0.5,0,1) と評価後の位置が違う(raw_location に書いた)。'
         'Sliding_Gate_Anim(キーフレーム)と Driven_Pillar_Driver(ドライバー)はファイルには素の値(x=0 / z=0)で保存してあるが、'
         'Blender はファイルを開いた時点でアニメ/ドライバーの結果を obj.location に書き戻すので、開いた後に API で読む location も評価後の値になる')
    note('Blender の癖: ファイルから読み込んだだけのパーティクルは、depsgraph が作り直された直後(コレクション除外の切り替え等)に実体が空になり、フレームを設定し直すと戻る。'
         '変換側で除外/表示を触る場合は注意。manifest の数はフレームを設定し直して評価した状態の値')
    note('Moss_Hair_Curves(CURVES 型)の bbox は評価後オブジェクトの bound_box から測っており、Blender 5.x は 4.2 よりカーブの半径(0.01m)ぶん大きく出る(4.2 と 5.2 の manifest の差はこの行と Legacy_NoNodes_Box だけ)')
    note('ボーンのポーズ(Banner_Rig)・Armature モディファイアは評価後の頂点に反映済み。リグ自体(ARMATURE)は false')
    note('画像: PNG 8bit/16bit/RGBA、JPEG、TGA、BMP、EXR、WebP、TIFF を Blender の保存機能(Image.save_render)で作った。16bit PNG は IHDR のビット深度を読んで確認済み')
    note('packed_wallpaper.png は .blend に埋め込み(Pack)、textures/ のファイルは削除してある。missing_crate.png は最初から存在しない(リンク切れ)。UV_Grid_Leftover は Blender の生成画像でファイルなし')
    # 画像の平均色 (patterns の確認用)
    scene.frame_current = FRAME_NOW
    metrics, rules = collect(scene, vl)
    for o, loc in RAWFIX:                         # 評価で原本に書き戻された値を、素の値に戻してから保存する
        o.location = loc
    man, mism = write_manifest(scene, vl, metrics, rules)
    bad = check_expect(metrics)
    # packed 画像のファイルを消す (保存より前に pack 済み)
    pk = os.path.join(TEXDIR, 'packed_wallpaper.png')
    bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=False)
    if os.path.exists(pk):
        os.remove(pk)
    if os.path.exists(BLEND + '1'):               # 二重保存でできた .blend1 バックアップは消す
        os.remove(BLEND + '1')
    man['images_in_blend'] = images_state()
    with open(MANIFEST, 'w', encoding='utf-8') as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    nverts = sum(o['approx_vertex_count'] for o in man['objects'])
    log('objects', len(man['objects']), 'export_true', sum(1 for o in man['objects'] if o['should_export']),
        'materials', len(bpy.data.materials), 'images', len(os.listdir(TEXDIR)), 'verts', nverts)
    log('declared-vs-derived mismatches:', mism)
    log('expectation failures:', bad)
    log('done in %.1fs' % (time.time() - t0))


# ----------------------------------------------------------------------------
# 検証: 開き直したファイルと manifest を突き合わせる
# ----------------------------------------------------------------------------
def main_verify():
    man = json.load(open(MANIFEST, encoding='utf-8'))
    scene = bpy.context.scene
    vl = bpy.context.view_layer
    problems = []
    info = {}
    if bpy.app.version_string != man['blender_version']:
        problems.append('version differs: %s vs manifest %s' % (bpy.app.version_string, man['blender_version']))
    if scene.name != man['active_scene']:
        problems.append('active scene %s != %s' % (scene.name, man['active_scene']))
    if vl.name != man['active_view_layer']:
        problems.append('active view layer %s != %s' % (vl.name, man['active_view_layer']))
    if scene.frame_current != man['frame_current']:
        problems.append('frame_current %s != %s' % (scene.frame_current, man['frame_current']))
    info['active_scene'] = scene.name
    info['active_view_layer'] = vl.name
    info['frame_current'] = scene.frame_current
    # ライブラリ
    for l in bpy.data.libraries:
        ap = bpy.path.abspath(l.filepath)
        if not os.path.exists(ap):
            problems.append('library missing: ' + l.filepath)
    raw_now = {}
    for d in man['objects']:
        if 'raw_location' in d and not d.get('library'):
            o = bpy.data.objects.get(d['name'])
            if o is not None:
                raw_now[d['name']] = r3(o.location)      # 評価する前の、ファイルに保存されている素の値
                if raw_now[d['name']] != d['raw_location']:
                    problems.append('%s raw location %s != %s' % (d['name'], raw_now[d['name']], d['raw_location']))
    info['raw_locations_before_evaluation'] = raw_now
    metrics, rules = collect(scene, vl)
    key_of = {}
    for o in bpy.data.objects:
        key_of[(o.name, o.library.filepath if o.library else None)] = o
    mk = set((d['name'], d.get('library')) for d in man['objects'])
    if set(key_of.keys()) != mk:
        problems.append('object set differs: only in file %s ; only in manifest %s' % (sorted(set(key_of) - mk), sorted(mk - set(key_of))))
    tol = lambda v: 2e-3 + 1e-6 * abs(v)
    n_ok = 0
    for d in man['objects']:
        o = key_of.get((d['name'], d.get('library')))
        if o is None:
            continue
        m = metrics[o.name_full]
        ok = True
        if o.type != d['type']:
            problems.append('%s type %s != %s' % (d['name'], o.type, d['type']))
            ok = False
        for i in range(3):
            if abs(m['center'][i] - d['world_bbox_center'][i]) > tol(d['world_bbox_center'][i]) or abs(m['size'][i] - d['world_bbox_size'][i]) > tol(d['world_bbox_size'][i]):
                problems.append('%s bbox differs: file c=%s s=%s manifest c=%s s=%s' % (d['name'], r3(m['center']), r3(m['size']), d['world_bbox_center'], d['world_bbox_size']))
                ok = False
                break
        if int(m['nverts']) != d['approx_vertex_count']:
            problems.append('%s vertex count %s != %s' % (d['name'], m['nverts'], d['approx_vertex_count']))
            ok = False
        inst = int(m['ninst']) if m['inst_center'] is not None else 1
        if inst != d['instances']:
            problems.append('%s instances %s != %s' % (d['name'], inst, d['instances']))
            ok = False
        derived, why = rules[o.name_full]
        if derived != d['should_export']:
            problems.append('%s should_export manifest=%s derived-from-file=%s (%s)' % (d['name'], d['should_export'], derived, why))
            ok = False
        n_ok += 1 if ok else 0
    info['objects_checked'] = len(man['objects'])
    info['objects_fully_matching'] = n_ok
    # 画像
    for im in man['image_files']:
        f = im.get('file')
        if im.get('missing') or im.get('generated'):
            continue
        if f == 'packed_wallpaper.png':
            continue
        if not os.path.exists(os.path.join(TEXDIR, f)):
            problems.append('image file missing on disk: ' + f)
    for st in images_state():
        if st['name'] == 'packed_wallpaper.png' and not st['packed']:
            problems.append('packed image is not packed')
    exp_bad = check_expect(metrics)
    problems += ['design expectation: ' + b for b in exp_bad]
    info['problems'] = problems
    info['export_true'] = sum(1 for d in man['objects'] if d['should_export'])
    rep = os.path.join(OUT, 'verify_report.json')
    with open(rep, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=1)
    log('VERIFY objects %d matching %d problems %d' % (info['objects_checked'], n_ok, len(problems)))
    for p in problems:
        log('  PROBLEM', p)
    if RENDER_PNG:
        scene.render.filepath = RENDER_PNG
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        log('rendered', RENDER_PNG, '%.1fs' % (time.time() - t0), scene.render.engine)


if MODE == 'verify':
    main_verify()
else:
    main_make()
