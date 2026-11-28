# -*- coding: utf-8 -*-
"""
make_theater.py  --  MMD ステージ変換ツールの「複雑ステージ」初見テスト用。
プロセニアム付きの劇場 (約 800 席) を、普通の制作者が使う作り方を混ぜて Blender で作る。

使い方 (4.2 / 5.2 どちらでも動く):
  <Blender> -b --factory-startup -P make_theater.py -- <出力フォルダ>

出力:
  <出力フォルダ>/theater.blend      リンク元の .blend
  <出力フォルダ>/textures/*.png      画像テクスチャ (スクリプト内で生成)
  <出力フォルダ>/reference_images/   .blend に pack した画像の控え (packed 専用画像の確認用)
  <出力フォルダ>/manifest.json       正解表 (保存した .blend を開き直し、評価後の値で測る)

座標: Z 上, 舞台は +Y 側 (プロセニアム壁が y=0)、客席は -Y 側。1 BU = 1 m。
"""
import bpy, bmesh, math, json, os, sys, zlib, struct, warnings, time
from collections import defaultdict
from mathutils import Vector, Matrix, Euler
import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
T0 = time.time()

argv = sys.argv
ARGS = argv[argv.index("--") + 1:] if "--" in argv else []
OUT = os.path.abspath(ARGS[0] if ARGS else "theater_out")
TEX = os.path.join(OUT, "textures")
REFIMG = os.path.join(OUT, "reference_images")
BLEND = os.path.join(OUT, "theater.blend")
for d in (OUT, TEX, REFIMG):
    os.makedirs(d, exist_ok=True)

VER_STR = bpy.app.version_string
NOTES = []
REG = {}          # object name -> dict(technique, should_export, why, appearance, instances, extra)

ACTIVE_SCENE = "Main_Theater"
ALT_SCENE = "Layout_B"
VL_SHOW = "Show"
VL_REHEARSAL = "Rehearsal"
FRAME_NOW = 25


# ===================================================================== 画像生成
def png_write(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.uint8)
    h, w, c = arr.shape
    ct = {1: 0, 3: 2, 4: 6}[c]
    rows = np.zeros((h, 1 + w * c), np.uint8)
    rows[:, 1:] = arr.reshape(h, w * c)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    data = (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ct, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
            + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(data)


def to8(img):
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def gen_wood(n=1024):
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    ph = n // 8
    pid = (y // ph).astype(np.int32)
    base = np.array([[0.55, 0.34, 0.17], [0.63, 0.41, 0.21], [0.48, 0.29, 0.14], [0.58, 0.37, 0.20]], np.float32)
    col = base[pid % 4]
    grain = 0.84 + 0.16 * np.sin(x * 0.07 + pid * 2.3 + 2.0 * np.sin(y * 0.045))
    col = col * grain[..., None]
    gap = ((y % ph) < 3) | (((x + pid * 173) % 600) < 3)
    col[gap] = (0.10, 0.06, 0.03)
    return to8(col)


def gen_carpet(n=512):
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    cell = 64
    chk = ((x // cell).astype(np.int32) + (y // cell).astype(np.int32)) % 2
    col = np.where(chk[..., None] == 0, np.array([0.45, 0.07, 0.12], np.float32), np.array([0.28, 0.04, 0.09], np.float32))
    dx = (x % cell) - cell / 2
    dy = (y % cell) - cell / 2
    col = np.where((np.abs(dx) + np.abs(dy) < 18)[..., None], np.array([0.88, 0.68, 0.22], np.float32), col)
    col = np.where((((x % cell) < 2) | ((y % cell) < 2))[..., None], np.array([0.65, 0.48, 0.12], np.float32), col)
    return to8(col)


def gen_curtain_red(n=1024):
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    fold = 0.72 + 0.28 * np.sin(x * 2 * np.pi / 64.0 + 0.6 * np.sin(y * 0.02))
    col = np.array([0.66, 0.06, 0.10], np.float32)[None, None, :] * fold[..., None]
    band = y > n * 0.92
    pat = ((x // 32).astype(np.int32) + (y // 16).astype(np.int32)) % 2
    gold = np.where(pat[..., None] == 0, np.array([0.88, 0.67, 0.20], np.float32), np.array([0.62, 0.45, 0.10], np.float32))
    col = np.where(band[..., None], gold, col)
    dots = (((x % 128) - 64) ** 2 + ((y % 128) - 64) ** 2) < 36
    col = np.where((dots & ~band)[..., None], np.array([0.85, 0.65, 0.2], np.float32), col)
    return to8(col)


def gen_stripe(n=512):
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    col = np.zeros((n, n, 3), np.float32)
    col[:] = (0.06, 0.09, 0.30)
    m = (x % 64) < 20
    col[m] = (0.88, 0.68, 0.20)
    m2 = ((x % 64) >= 28) & ((x % 64) < 31)
    col[m2] = (0.85, 0.85, 0.90)
    return to8(col)


def gen_seat(n=256):
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    w = (((x // 8).astype(np.int32) + (y // 8).astype(np.int32)) % 2)
    col = np.where(w[..., None] == 0, np.array([0.05, 0.36, 0.40], np.float32), np.array([0.08, 0.46, 0.49], np.float32))
    return to8(col)


def gen_backdrop(H=2048, W=4096):
    rs = np.random.RandomState(7)
    t = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    top = np.array([0.04, 0.03, 0.22], np.float32)
    mid = np.array([0.62, 0.22, 0.38], np.float32)
    hor = np.array([0.98, 0.58, 0.20], np.float32)
    g1 = np.clip(t / 0.55, 0, 1)[..., None]
    g2 = np.clip((t - 0.55) / 0.30, 0, 1)[..., None]
    grad = top * (1 - g1) + mid * g1
    grad = grad * (1 - g2) + hor * g2
    img = np.empty((H, W, 3), np.float32)
    img[:] = grad
    yy = np.arange(H)[:, None]
    xx = np.arange(W)[None, :]
    d = np.sqrt((xx - 3000.0) ** 2 + (yy - 450.0) ** 2)
    img += (0.35 * np.exp(-(d / 480.0) ** 2))[..., None] * np.array([1.0, 0.9, 0.6], np.float32)
    img = np.where((d < 170)[..., None], np.array([0.98, 0.95, 0.72], np.float32), img)
    for _ in range(700):
        sx = rs.randint(2, W - 2)
        sy = rs.randint(2, int(H * 0.5))
        img[sy - 1:sy + 2, sx - 1:sx + 2] = 1.0
    heights = rs.randint(90, 380, size=W // 64 + 1)
    hcol = np.repeat(heights, 64)[:W]
    mask = yy > (H - hcol[None, :])
    img = np.where(mask[..., None], np.array([0.03, 0.03, 0.07], np.float32), img)
    rnd = rs.rand(H // 24 + 2, W // 16 + 2)
    lit = (rnd[yy // 24, xx // 16] > 0.62) & ((xx % 16) < 8) & ((yy % 24) < 12)
    img = np.where((mask & lit)[..., None], np.array([0.95, 0.80, 0.30], np.float32), img)
    return to8(img)


def gen_flat_tree(n=1024):
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    alpha = np.zeros((n, n), np.float32)
    col = np.zeros((n, n, 3), np.float32)
    trunk = (np.abs(x - 512) < 46) & (y > 600) & (y < 1000)
    col[trunk] = (0.35, 0.20, 0.09)
    alpha[trunk] = 1.0
    crown = np.zeros((n, n), np.float32)
    for cx, cy, r in ((512, 420, 300), (340, 560, 190), (690, 540, 200)):
        dd = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        crown = np.maximum(crown, np.clip((r - dd) / 3.0, 0, 1))
    green = np.stack([0.10 + 0.08 * np.sin(x * 0.05), 0.45 + 0.15 * np.sin(y * 0.03 + x * 0.02), 0.12 + 0.05 * np.cos(x * 0.04)], -1)
    col = np.where((crown > 0.5)[..., None], green, col)
    alpha = np.maximum(alpha, crown)
    return to8(np.concatenate([col, alpha[..., None]], -1))


def gen_flat_house(W=1024, H=768):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    col = np.zeros((H, W, 3), np.float32)
    alpha = np.zeros((H, W), np.float32)
    body = (x > 192) & (x < 832) & (y > 330) & (y < 740)
    col[body] = (0.93, 0.88, 0.72)
    alpha[body] = 1
    # roof triangle: apex (512,60), base y=340 from x=140..884
    roof = (y > 60) & (y < 340) & (np.abs(x - 512) < (y - 60) / 280.0 * 372.0)
    col[roof] = (0.55, 0.15, 0.10)
    alpha[roof] = 1
    chim = (x > 700) & (x < 760) & (y > 130) & (y < 260)
    col[chim] = (0.50, 0.25, 0.20)
    alpha[chim] = 1
    door = (x > 460) & (x < 564) & (y > 520) & (y < 740)
    col[door] = (0.38, 0.22, 0.10)
    for wx in (260, 664):
        win = (x > wx) & (x < wx + 100) & (y > 420) & (y < 530)
        col[win] = (0.98, 0.82, 0.35)
        bar = ((np.abs(x - (wx + 50)) < 3) | (np.abs(y - 475) < 3)) & win
        col[bar] = (0.30, 0.20, 0.10)
    return to8(np.concatenate([col, alpha[..., None]], -1))


def gen_fold(w=256, h=16):
    x = np.arange(w, dtype=np.float32)[None, :].repeat(h, 0)
    v = 0.5 + 0.5 * np.sin(2 * np.pi * x / w)
    return to8(np.stack([v, v, v], -1))


def gen_emblem(n=512):
    y, x = np.mgrid[0:n, 0:n].astype(np.float32)
    cx = cy = n / 2.0
    dx, dy = x - cx, y - cy
    r = np.sqrt(dx * dx + dy * dy)
    th = np.arctan2(dy, dx)
    col = np.zeros((n, n, 3), np.float32)
    col[:] = (0.35, 0.05, 0.08)
    col = np.where((r < 235)[..., None], np.array([0.06, 0.08, 0.32], np.float32), col)
    ring = (r > 200) & (r < 225)
    col = np.where(ring[..., None], np.array([0.90, 0.70, 0.22], np.float32), col)
    star = r < 150 * (0.38 + 0.62 * np.abs(np.cos(2.5 * (th - np.pi / 2))))
    col = np.where(star[..., None], np.array([0.95, 0.78, 0.30], np.float32), col)
    return to8(col)


IMAGE_FILES = {}   # key -> filename


def make_images():
    specs = [
        ("wood_planks.png", gen_wood),
        ("carpet_tile.png", gen_carpet),
        ("curtain_red.png", gen_curtain_red),
        ("curtain_stripe.png", gen_stripe),
        ("seat_fabric.png", gen_seat),
        ("backdrop_sky_4096.png", gen_backdrop),
        ("flat_tree.png", gen_flat_tree),
        ("flat_house.png", gen_flat_house),
        ("curtain_fold_height.png", gen_fold),
    ]
    for fn, gen in specs:
        png_write(os.path.join(TEX, fn), gen())
        IMAGE_FILES[fn] = os.path.join(TEX, fn)
    # packed 専用画像: textures/ には置かない (控えは reference_images/)
    png_write(os.path.join(REFIMG, "emblem_packed.png"), gen_emblem())
    IMAGE_FILES["emblem_packed.png"] = os.path.join(REFIMG, "emblem_packed.png")


def load_image(fn, noncolor=False, pack=False):
    img = bpy.data.images.load(IMAGE_FILES[fn], check_existing=False)
    img.name = fn
    if noncolor:
        img.colorspace_settings.name = "Non-Color"
    if pack:
        img.pack()
    return img


# ===================================================================== 色・マテリアル
def srgb2lin(c):
    return tuple(((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c)


def col4(c):
    l = srgb2lin(c)
    return (l[0], l[1], l[2], 1.0)


GOLD = (0.88, 0.68, 0.24)         # プロシージャル金の代表色 (sRGB)
GOLD_A = (0.80, 0.58, 0.15)
GOLD_B = (0.96, 0.78, 0.32)
MARBLE_A = (0.92, 0.90, 0.84)
MARBLE_B = (0.70, 0.72, 0.66)
MARBLE = (0.81, 0.81, 0.75)
WALL_BURG = (0.40, 0.07, 0.10)
CEIL_CREAM = (0.86, 0.80, 0.62)
STAGE_BLACK = (0.07, 0.07, 0.08)
STEEL = (0.16, 0.16, 0.18)
LEG_RED = (0.40, 0.04, 0.07)
NAVY = (0.08, 0.10, 0.35)
PIT_COL = (0.14, 0.14, 0.22)
GLASS = (0.75, 0.88, 1.00)
EXIT_GREEN = (0.10, 1.00, 0.30)
WHITE = (1.0, 1.0, 1.0)
ROPE_RED = (0.75, 0.05, 0.08)
PINK = (0.90, 0.30, 0.50)
PLYWOOD = (0.62, 0.50, 0.33)
PROP_BROWN = (0.45, 0.28, 0.14)
CHAIR_BLUE = (0.15, 0.25, 0.60)
CONFETTI = (1.0, 0.30, 0.55)
GREY_CARD = (0.8, 0.8, 0.8)
SEAT_STEEL = (0.10, 0.10, 0.12)
BALC_COL = (0.45, 0.10, 0.12)


def new_mat(name):
    m = bpy.data.materials.new(name)
    try:
        if hasattr(m, "use_nodes"): m.use_nodes = True   # 6.0 で属性ごと削除予定
    except Exception:
        pass
    return m


def set_blend(m, mode):
    # 4.2 は blend_method + surface_render_method、5.x は surface_render_method が本体
    try:
        if hasattr(m, "surface_render_method"):
            m.surface_render_method = "BLENDED" if mode == "BLEND" else "DITHERED"
    except Exception:
        pass
    try:
        if hasattr(m, "blend_method"):
            m.blend_method = "BLEND" if mode == "BLEND" else "HASHED"
    except Exception:
        pass


def _bsdf(m):
    nt = m.node_tree
    return nt.nodes["Principled BSDF"], nt.nodes["Material Output"], nt


def mat_color(name, rgb, rough=0.6, metallic=0.0, alpha=None):
    m = new_mat(name)
    b, o, nt = _bsdf(m)
    b.inputs["Base Color"].default_value = col4(rgb)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metallic
    if alpha is not None:
        b.inputs["Alpha"].default_value = alpha
        set_blend(m, "BLEND")
    return m


def mat_image(name, img, mapping_scale=None, rough=0.7, use_alpha=False, glow=0.0):
    m = new_mat(name)
    b, o, nt = _bsdf(m)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    vec_src = None
    if mapping_scale is not None:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = mapping_scale
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    if use_alpha:
        nt.links.new(tex.outputs["Alpha"], b.inputs["Alpha"])
        set_blend(m, "HASHED")
    if glow > 0:
        nt.links.new(tex.outputs["Color"], b.inputs["Emission Color"])
        b.inputs["Emission Strength"].default_value = glow
    return m


def mat_gold(name="Mat_Gold"):
    m = new_mat(name)
    b, o, nt = _bsdf(m)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 38.0
    nz.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = col4(GOLD_A)
    ramp.color_ramp.elements[1].color = col4(GOLD_B)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    ma = nt.nodes.new("ShaderNodeMath")
    ma.operation = "MULTIPLY_ADD"
    ma.inputs[1].default_value = 0.25
    ma.inputs[2].default_value = 0.22
    nt.links.new(nz.outputs["Fac"], ma.inputs[0])
    nt.links.new(ma.outputs["Value"], b.inputs["Roughness"])
    b.inputs["Metallic"].default_value = 0.9
    return m


def mat_marble(name="Mat_Marble"):
    m = new_mat(name)
    b, o, nt = _bsdf(m)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 2.2
    nz.inputs["Detail"].default_value = 8.0
    try:
        nz.inputs["Distortion"].default_value = 1.5
    except Exception:
        pass
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = col4(MARBLE_A)
    ramp.color_ramp.elements[1].color = col4(MARBLE_B)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.25
    return m


def mat_emission(name, rgb, strength=6.0):
    m = new_mat(name)
    b, o, nt = _bsdf(m)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = col4(rgb)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], o.inputs["Surface"])
    nt.nodes.remove(b)
    return m


def mat_principled_emission(name, rgb, strength=4.0):
    m = new_mat(name)
    b, o, nt = _bsdf(m)
    b.inputs["Base Color"].default_value = (0, 0, 0, 1)
    b.inputs["Emission Color"].default_value = col4(rgb)
    b.inputs["Emission Strength"].default_value = strength
    return m


# ===================================================================== メッシュ作成
class MB:
    """箱・円柱・押し出しなどを 1 つのメッシュにまとめるビルダー"""

    def __init__(self):
        self.v, self.f, self.mi = [], [], []

    def _add(self, verts, faces, mat):
        o = len(self.v)
        self.v.extend(verts)
        for f in faces:
            self.f.append(tuple(i + o for i in f))
            self.mi.append(mat)

    def box(self, c, s, mat=0, rz=0.0):
        cx, cy, cz = c
        sx, sy, sz = s[0] / 2, s[1] / 2, s[2] / 2
        pts = [(-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),
               (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz)]
        if rz:
            ca, sa = math.cos(rz), math.sin(rz)
            pts = [(x * ca - y * sa, x * sa + y * ca, z) for x, y, z in pts]
        verts = [(cx + x, cy + y, cz + z) for x, y, z in pts]
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        self._add(verts, faces, mat)

    def cyl(self, c, r, h, n=12, axis="Z", mat=0, r2=None):
        r2 = r if r2 is None else r2
        loc = []
        for k in range(2):
            rr = r if k == 0 else r2
            for i in range(n):
                a = 2 * math.pi * i / n
                loc.append((rr * math.cos(a), rr * math.sin(a), (-h / 2 if k == 0 else h / 2)))

        def mp(p):
            u, v, w = p
            if axis == "Z":
                q = (u, v, w)
            elif axis == "X":
                q = (w, u, v)
            else:
                q = (v, w, u)
            return (c[0] + q[0], c[1] + q[1], c[2] + q[2])

        verts = [mp(p) for p in loc]
        faces = []
        for i in range(n):
            j = (i + 1) % n
            faces.append((i, j, n + j, n + i))
        faces.append(tuple(reversed(range(n))))
        faces.append(tuple(range(n, 2 * n)))
        self._add(verts, faces, mat)

    def prism(self, pts, plane, lo, hi, mat=0):
        """2D 多角形 pts を plane ('XZ' なら Y 方向, 'YZ' なら X 方向, 'XY' なら Z 方向) に lo..hi 押し出す"""
        n = len(pts)

        def mp(p, d):
            a, b = p
            if plane == "XZ":
                return (a, d, b)
            if plane == "YZ":
                return (d, a, b)
            return (a, b, d)

        verts = [mp(p, lo) for p in pts] + [mp(p, hi) for p in pts]
        faces = []
        for i in range(n):
            j = (i + 1) % n
            faces.append((i, j, n + j, n + i))
        faces.append(tuple(reversed(range(n))))
        faces.append(tuple(range(n, 2 * n)))
        self._add(verts, faces, mat)

    def quad(self, p0, p1, p2, p3, mat=0):
        self._add([p0, p1, p2, p3], [(0, 1, 2, 3)], mat)

    def build(self, name, uv_scale=1.0, recalc=True):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        me.update()
        if self.mi:
            me.polygons.foreach_set("material_index", self.mi)
        if recalc:
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(me)
            bm.free()
        box_uv(me, uv_scale)
        return me


def box_uv(me, scale=1.0):
    """面の向きで投影軸を選ぶ「箱投影」UV (単位はメートル × scale)"""
    uvl = me.uv_layers.new(name="UVMap")
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    uv = np.zeros((len(me.loops), 2), np.float32)
    for p in me.polygons:
        n = p.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        for li in p.loop_indices:
            v = co[me.loops[li].vertex_index]
            if ax == 0:
                uv[li] = (v[1], v[2])
            elif ax == 1:
                uv[li] = (v[0], v[2])
            else:
                uv[li] = (v[0], v[1])
    uv *= scale
    uvl.data.foreach_set("uv", uv.reshape(-1))


def grid_data(nx, nz, x0, x1, z0, z1, y=0.0, u0=0.0, u1=1.0, v0=0.0, v1=1.0):
    """XZ 面の格子 (法線 -Y = 客席側)。 (verts, faces, loop_uv)"""
    verts, uvs_v = [], []
    for j in range(nz + 1):
        for i in range(nx + 1):
            verts.append((x0 + (x1 - x0) * i / nx, y, z0 + (z1 - z0) * j / nz))
            uvs_v.append((u0 + (u1 - u0) * i / nx, v0 + (v1 - v0) * j / nz))
    faces, uvs = [], []
    for j in range(nz):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 2, a + nx + 1
            faces.append((a, b, c, d))
            for k in (a, b, c, d):
                uvs.append(uvs_v[k])
    return verts, faces, uvs


def mesh_from_grids(name, grids):
    verts, faces, uvs = [], [], []
    for gv, gf, gu in grids:
        o = len(verts)
        verts.extend(gv)
        faces.extend([tuple(i + o for i in f) for f in gf])
        uvs.extend(gu)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", np.array(uvs, np.float32).reshape(-1))
    return me


def grid_mesh(name, nx, nz, x0, x1, z0, z1, y=0.0):
    return mesh_from_grids(name, [grid_data(nx, nz, x0, x1, z0, z1, y)])


def poly_curve(name, pts, cyclic=False, bevel=0.0, res=3, dims="3D"):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = dims
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = (p[0], p[1], p[2], 1.0)
    sp.use_cyclic_u = cyclic
    cu.bevel_depth = bevel
    cu.bevel_resolution = res
    return cu


# ===================================================================== シーン組み立て用ヘルパ
def wipe_all():
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.lights,
                 bpy.data.cameras, bpy.data.images, bpy.data.node_groups, bpy.data.textures,
                 bpy.data.particles, bpy.data.collections, bpy.data.worlds, bpy.data.actions):
        for it in list(coll):
            try:
                coll.remove(it)
            except Exception:
                pass
    if hasattr(bpy.data, "hair_curves"):
        for it in list(bpy.data.hair_curves):
            bpy.data.hair_curves.remove(it)


def mk_coll(name, parent):
    c = bpy.data.collections.new(name)
    parent.children.link(c)
    return c


def new_obj(name, data, coll, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), parent=None):
    ob = bpy.data.objects.new(name, data)
    coll.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = rot
    ob.scale = scale
    if parent is not None:
        ob.parent = parent
    return ob


def add_mats(ob, *mats):
    for m in mats:
        ob.data.materials.append(m)


def look_at(ob, target):
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def app_img(fn):
    return {"type": "image", "image": fn}


def app_col(rgb):
    return {"type": "color", "rgb": [round(v, 4) for v in rgb], "rgb_space": "srgb"}


def app_proc(rgb):
    return {"type": "procedural", "dominant_rgb": [round(v, 4) for v in rgb]}


def app_tr(alpha, rgb):
    return {"type": "transparent", "alpha": alpha, "rgb": [round(v, 4) for v in rgb]}


def app_alpha(fn):
    return {"type": "alpha_image", "image": fn}


def app_emis(rgb):
    return {"type": "emission", "rgb": [round(v, 4) for v in rgb]}


APP_NONE = {"type": "none"}


def reg(ob, technique, should_export, why, appearance=None, instances=1, **extra):
    REG[ob.name] = dict(technique=technique, should_export=bool(should_export), why=why,
                        appearance=appearance if appearance is not None else APP_NONE,
                        instances=instances, extra=extra)


def find_lc(lc, name):
    if lc.name == name:
        return lc
    for c in lc.children:
        r = find_lc(c, name)
        if r is not None:
            return r
    return None


def sock(node, name, side="inputs"):
    cands = [s for s in getattr(node, side) if s.name == name]
    en = [s for s in cands if s.enabled]
    return (en or cands)[0]


# ---- Geometry Nodes 補助
def ng_new(name):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi = ng.nodes.new("NodeGroupInput")
    go = ng.nodes.new("NodeGroupOutput")
    return ng, gi, go


def gnode(ng, t, **props):
    n = ng.nodes.new(t)
    for k, v in props.items():
        setattr(n, k, v)
    return n


def glink(ng, a, b):
    ng.links.new(a, b)


def add_gn(ob, ng, name="GeometryNodes"):
    m = ob.modifiers.new(name, "NODES")
    m.node_group = ng
    return m


# ===================================================================== メイン構築
def build():
    global WIN, SC, VL_SH, VL_RE
    wipe_all()
    make_images()

    wm = bpy.data.window_managers[0]
    WIN = wm.windows[0]
    old_scenes = list(bpy.data.scenes)
    sc = bpy.data.scenes.new(ACTIVE_SCENE)
    WIN.scene = sc
    for s in old_scenes:
        bpy.data.scenes.remove(s)
    sc_alt = bpy.data.scenes.new(ALT_SCENE)
    SC = sc

    # ---- ビューレイヤー: 先頭 = Rehearsal(開いたときのものではない), 2 番目 = Show(開いたときのレイヤー)
    vl_re = sc.view_layers[0]
    vl_re.name = VL_REHEARSAL
    vl_sh = sc.view_layers.new(VL_SHOW)
    VL_SH, VL_RE = vl_sh, vl_re
    WIN.view_layer = vl_sh

    # ---- 画像読み込み
    I = {}
    I["wood"] = load_image("wood_planks.png")
    I["carpet"] = load_image("carpet_tile.png")
    I["curtain"] = load_image("curtain_red.png")
    I["stripe"] = load_image("curtain_stripe.png")
    I["seat"] = load_image("seat_fabric.png")
    I["sky"] = load_image("backdrop_sky_4096.png")
    I["tree"] = load_image("flat_tree.png")
    I["house"] = load_image("flat_house.png")
    I["fold"] = load_image("curtain_fold_height.png", noncolor=True)
    I["emblem"] = load_image("emblem_packed.png", pack=True)

    # ---- マテリアル
    M = {}
    M["wood"] = mat_image("Mat_StageWood", I["wood"], mapping_scale=(1, 1, 1), rough=0.45)
    M["carpet"] = mat_image("Mat_CarpetTile", I["carpet"], mapping_scale=(0.5, 0.5, 1.0), rough=0.9)
    M["curtain"] = mat_image("Mat_CurtainVelvet", I["curtain"], rough=0.95)
    M["stripe"] = mat_image("Mat_BorderStripe", I["stripe"], mapping_scale=(5.0, 1.0, 1.0), rough=0.9)
    M["seat"] = mat_image("Mat_SeatFabric", I["seat"], rough=0.85)
    M["sky"] = mat_image("Mat_BackdropSky", I["sky"], rough=1.0, glow=0.7)
    M["tree"] = mat_image("Mat_FlatTree", I["tree"], rough=1.0, use_alpha=True, glow=0.3)
    M["house"] = mat_image("Mat_FlatHouse", I["house"], rough=1.0, use_alpha=True, glow=0.3)
    M["emblem"] = mat_image("Mat_Emblem", I["emblem"], rough=0.5)
    M["gold"] = mat_gold()
    M["marble"] = mat_marble()
    M["wall"] = mat_color("Mat_WallBurgundy", WALL_BURG, 0.8)
    M["ceil"] = mat_color("Mat_CeilingCream", CEIL_CREAM, 0.9)
    M["black"] = mat_color("Mat_StageBlack", STAGE_BLACK, 0.95)
    M["steel"] = mat_color("Mat_SteelDark", STEEL, 0.4, metallic=0.6)
    M["leg"] = mat_color("Mat_LegRed", LEG_RED, 0.95)
    M["navy"] = mat_color("Mat_BorderNavy", NAVY, 0.9)
    M["pit"] = mat_color("Mat_PitFloor", PIT_COL, 0.8)
    M["glass"] = mat_color("Mat_GlassBead", GLASS, 0.05, alpha=0.3)
    M["exit"] = mat_emission("Mat_ExitGlow", EXIT_GREEN, 6.0)
    M["exit_text"] = mat_principled_emission("Mat_ExitText", WHITE, 5.0)
    M["rope"] = mat_color("Mat_RopeRed", ROPE_RED, 0.7)
    M["pink"] = mat_color("Mat_Flower", PINK, 0.6)
    M["ply"] = mat_color("Mat_Plywood", PLYWOOD, 0.8)
    M["prop"] = mat_color("Mat_PropWood", PROP_BROWN, 0.6)
    M["chair"] = mat_color("Mat_ChairBlue", CHAIR_BLUE, 0.7)
    M["confetti"] = mat_color("Mat_Confetti", CONFETTI, 0.6)
    M["card"] = mat_color("Mat_BounceCard", GREY_CARD, 0.9)
    M["seatframe"] = mat_color("Mat_SeatFrame", SEAT_STEEL, 0.4, metallic=0.5)
    M["balc"] = mat_color("Mat_BalconyFascia", BALC_COL, 0.7)
    M["alt"] = mat_color("Mat_AltLayout", (0.2, 0.5, 0.3), 0.8)
    M["guide"] = mat_color("Mat_Guide", (0.1, 1.0, 1.0), 0.5)

    # ---- コレクション
    root = sc.collection
    C = {}
    for nm in ("Col_Architecture", "Col_Seating", "Col_SeatRow_Source", "Col_Curtains", "Col_Rigging", "Col_Lights",
               "Col_Scenery", "Col_Signs", "Col_Guides", "Col_Backstage", "Col_Rehearsal_Set", "Col_Show_Dressing",
               "Col_Cameras"):
        C[nm] = mk_coll(nm, root)
    C_unlinked = bpy.data.collections.new("Col_Unlinked")      # どのシーンにも繋がない
    C_unlinked.use_fake_user = True
    C_alt = bpy.data.collections.new("Col_Alt_Only")
    sc_alt.collection.children.link(C_alt)
    sc_alt.collection.children.link(C["Col_Architecture"])    # 建築は両方のシーンで共有
    C["Col_Backstage"].hide_render = True                      # コレクションのカメラアイコンを切る

    # ---- ワールド
    world = bpy.data.worlds.new("World_Theater")
    try:
        if hasattr(world, "use_nodes"): world.use_nodes = True   # 6.0 で属性ごと削除予定
    except Exception:
        pass
    bgn = world.node_tree.nodes.get("Background")
    if bgn:
        bgn.inputs["Color"].default_value = (0.20, 0.19, 0.22, 1.0)
        bgn.inputs["Strength"].default_value = 0.6
    sc.world = world
    sc_alt.world = world

    A = C["Col_Architecture"]

    # =========================================================== 建築
    # 舞台床
    mb = MB()
    mb.box((0, 6.0, 0.85), (24.0, 14.4, 0.3))
    ob = new_obj("Floor_Stage", mb.build("Floor_Stage", 0.25), A)
    add_mats(ob, M["wood"])
    reg(ob, "plain mesh, image texture + Mapping", True, "舞台の床", app_img("wood_planks.png"))

    # 客席の傾斜床 (ピットを Boolean でくり抜く)
    mb = MB()
    mb.prism([(-1.2, 0.0), (-3.2, 0.0), (-26.0, 2.736), (-26.0, -3.0), (-1.2, -3.0)], "YZ", -12.0, 12.0)
    me = mb.build("Floor_House", 1.0)
    ob_fh = new_obj("Floor_House", me, A)
    add_mats(ob_fh, M["carpet"])
    mb = MB()
    mb.box((0, -2.1, -0.75), (16.0, 2.2, 5.5))
    me_c = mb.build("Pit_Cutter", 1.0)
    ob_pc = new_obj("Pit_Cutter", me_c, A)
    ob_pc.display_type = "BOUNDS"
    ob_pc.hide_render = True
    bm_ = ob_fh.modifiers.new("PitCut", "BOOLEAN")
    bm_.operation = "DIFFERENCE"
    bm_.object = ob_pc
    bm_.solver = "EXACT"
    reg(ob_fh, "mesh + boolean difference (cutter object), carpet tile via Mapping node", True,
        "客席の傾斜床。オーケストラピット部分を Boolean でくり抜いてある", app_img("carpet_tile.png"))
    reg(ob_pc, "boolean cutter, display=BOUNDS, hide_render", False,
        "Boolean 用カッター (レンダー除外・表示は BOUNDS)。後でビューレイヤー側で目アイコンも切る")

    mb = MB()
    mb.box((0, -2.2, -2.6), (16.0, 2.0, 0.2))
    ob = new_obj("Pit_Floor", mb.build("Pit_Floor", 1.0), A)
    add_mats(ob, M["pit"])
    reg(ob, "plain mesh", True, "オーケストラピットの底", app_col(PIT_COL))

    # ピットの手すり (金・ベベル付きカーブ)
    cu = poly_curve("Pit_Rail", [(-8.1, -1.3, 0.95), (-8.1, -3.3, 0.95), (8.1, -3.3, 0.95), (8.1, -1.3, 0.95)], bevel=0.05)
    ob = new_obj("Pit_Rail", cu, A)
    cu.materials.append(M["gold"])
    reg(ob, "CURVE with bevel_depth, procedural gold", True, "ピットの手すり", app_proc(GOLD))

    # ピット前のロープ (Geometry Nodes だけで作る = 入力メッシュ無し)
    me = bpy.data.meshes.new("Rope_Barrier")
    ob_rope = new_obj("Rope_Barrier", me, A)
    ng, gi, go = ng_new("GN_RopeBarrier")
    ln = gnode(ng, "GeometryNodeCurvePrimitiveLine")
    ln.inputs["Start"].default_value = (-8.0, -4.0, 0.85)
    ln.inputs["End"].default_value = (8.0, -4.0, 0.85)
    rs = gnode(ng, "GeometryNodeResampleCurve")
    try:
        rs.mode = "COUNT"
    except Exception:
        pass
    sock(rs, "Count").default_value = 40
    glink(ng, ln.outputs["Curve"], rs.inputs["Curve"])
    sp = gnode(ng, "GeometryNodeSplineParameter")
    mth = gnode(ng, "ShaderNodeMath", operation="MULTIPLY")
    mth.inputs[1].default_value = math.pi
    glink(ng, sp.outputs["Factor"], mth.inputs[0])
    sn = gnode(ng, "ShaderNodeMath", operation="SINE")
    glink(ng, mth.outputs["Value"], sn.inputs[0])
    sg = gnode(ng, "ShaderNodeMath", operation="MULTIPLY")
    sg.inputs[1].default_value = -0.35
    glink(ng, sn.outputs["Value"], sg.inputs[0])
    cz = gnode(ng, "ShaderNodeCombineXYZ")
    glink(ng, sg.outputs["Value"], cz.inputs["Z"])
    spos = gnode(ng, "GeometryNodeSetPosition")
    glink(ng, rs.outputs["Curve"], spos.inputs["Geometry"])
    glink(ng, cz.outputs["Vector"], spos.inputs["Offset"])
    circ = gnode(ng, "GeometryNodeCurvePrimitiveCircle")
    circ.inputs["Resolution"].default_value = 8
    circ.inputs["Radius"].default_value = 0.03
    c2m = gnode(ng, "GeometryNodeCurveToMesh")
    glink(ng, spos.outputs["Geometry"], c2m.inputs["Curve"])
    glink(ng, circ.outputs["Curve"], c2m.inputs["Profile Curve"])
    smat = gnode(ng, "GeometryNodeSetMaterial")
    smat.inputs["Material"].default_value = M["rope"]
    glink(ng, c2m.outputs["Mesh"], smat.inputs["Geometry"])
    glink(ng, smat.outputs["Geometry"], go.inputs[0])
    add_gn(ob_rope, ng)
    reg(ob_rope, "Geometry Nodes only (line -> sag -> curve to mesh, material set inside GN, no input mesh)", True,
        "ピット前のロープ。マテリアルは GN の Set Material", app_col(ROPE_RED))

    # プロセニアム壁 (Boolean でアーチ型にくり抜き)
    mb = MB()
    mb.box((0, 0.2, 6.25), (26.0, 0.8, 14.5))
    ob_pw = new_obj("Proscenium_Wall", mb.build("Proscenium_Wall", 0.2), A)
    add_mats(ob_pw, M["marble"])
    arc = [(-6.0, 0.9), (6.0, 0.9)] + [(6.0 * math.cos(math.pi * k / 16), 4.5 + 6.0 * math.sin(math.pi * k / 16)) for k in range(0, 17)]
    mb = MB()
    mb.prism(arc, "XZ", -1.0, 1.2)
    ob_cut = new_obj("Proscenium_Cutter", mb.build("Proscenium_Cutter", 1.0), A)
    ob_cut.display_type = "WIRE"
    ob_cut.hide_render = True
    ob_cut.hide_viewport = True
    bm_ = ob_pw.modifiers.new("ArchCut", "BOOLEAN")
    bm_.operation = "DIFFERENCE"
    bm_.object = ob_cut
    bm_.solver = "EXACT"
    reg(ob_pw, "mesh + boolean difference (arch cutter), procedural marble", True, "プロセニアム壁 (アーチ型の開口)", app_proc(MARBLE))
    reg(ob_cut, "boolean cutter, hide_viewport + hide_render", False, "アーチ型のカッター。モニターアイコンもカメラアイコンも切ってある")

    # 額縁のアーチ (金・ベベルオブジェクト付きカーブ)
    prof = poly_curve("Frame_Profile", [(-0.275, -0.125, 0), (0.275, -0.125, 0), (0.275, 0.125, 0), (-0.275, 0.125, 0)], cyclic=True)
    ob_prof = new_obj("Frame_Profile", prof, A, loc=(0, 0, -6))
    ob_prof.hide_render = True
    arc_pts = [(-6.2, -0.3, 0.9), (-6.2, -0.3, 4.5)] + [
        (6.2 * math.cos(math.pi - math.pi * k / 24), -0.3, 4.5 + 6.2 * math.sin(math.pi - math.pi * k / 24)) for k in range(1, 24)
    ] + [(6.2, -0.3, 4.5), (6.2, -0.3, 0.9)]
    cu = poly_curve("Proscenium_Frame", arc_pts)
    cu.bevel_mode = "OBJECT"
    cu.bevel_object = ob_prof
    cu.use_fill_caps = True
    ob = new_obj("Proscenium_Frame", cu, A)
    cu.materials.append(M["gold"])
    reg(ob, "CURVE with bevel_object (profile curve), procedural gold", True, "プロセニアムの額縁 (金の枠)", app_proc(GOLD))
    reg(ob_prof, "bevel profile curve helper, hidden (eye) + hide_render", False, "額縁の断面プロファイル用の補助カーブ")

    # 金のピラスター: Mirror + Bevel
    mb = MB()
    mb.box((-7.4, -0.45, 5.5), (1.0, 0.5, 9.0))
    mb.box((-7.4, -0.5, 1.2), (1.4, 0.7, 0.4))
    mb.box((-7.4, -0.5, 10.1), (1.4, 0.7, 0.4))
    ob = new_obj("Gold_Pilasters", mb.build("Gold_Pilasters", 0.5), A)
    add_mats(ob, M["gold"])
    mm = ob.modifiers.new("Mirror", "MIRROR")
    mm.use_axis = (True, False, False)
    bv = ob.modifiers.new("Bevel", "BEVEL")
    bv.width = 0.04
    bv.segments = 2
    reg(ob, "mesh + Mirror(X) + Bevel, procedural gold", True, "左右のピラスター。Mirror で 2 本になる", app_proc(GOLD), instances=2)

    # 金の壷: Mirror + Subsurf (ビューポート 1 / レンダー 2)
    mb = MB()
    mb.cyl((-9.2, 1.4, 1.35), 0.4, 0.7, n=16)
    mb.cyl((-9.2, 1.4, 1.85), 0.55, 0.5, n=16)
    mb.cyl((-9.2, 1.4, 2.25), 0.3, 0.3, n=16)
    ob = new_obj("Gold_Urns", mb.build("Gold_Urns", 0.5), A)
    add_mats(ob, M["gold"])
    ob.modifiers.new("Mirror", "MIRROR").use_axis = (True, False, False)
    ss = ob.modifiers.new("Subsurf", "SUBSURF")
    ss.levels = 1
    ss.render_levels = 2
    reg(ob, "mesh + Mirror(X) + Subsurf (viewport 1 / render 2), procedural gold", True,
        "舞台袖の壷。ビューポートとレンダーでサブディビのレベルが違う (頂点数はビューポート評価)", app_proc(GOLD), instances=2)

    # 紋章 (packed 画像のみ)
    ob = new_obj("Proscenium_Emblem", grid_mesh("Proscenium_Emblem", 1, 1, -0.55, 0.55, 12.3, 13.4, y=-0.4), A)
    add_mats(ob, M["emblem"])
    reg(ob, "plane, image only packed in .blend (no file in textures/)", True,
        "アーチ上の紋章。画像は .blend に pack されているだけで textures/ にファイルは無い (控えは reference_images/)",
        app_img("emblem_packed.png"))

    # 劇場名の立体文字
    tcu = bpy.data.curves.new("Title_Text", "FONT")
    tcu.body = "GRAND OPERA"
    tcu.size = 0.55
    tcu.extrude = 0.05
    tcu.align_x = "CENTER"
    ob = new_obj("Title_Text", tcu, A, loc=(0, -0.5, 11.25), rot=(math.pi / 2, 0, 0))
    tcu.materials.append(M["gold"])
    reg(ob, "FONT (3D text, extrude), procedural gold", True, "劇場名の立体文字", app_proc(GOLD))

    # 客席側の壁・天井: 平面 + Solidify
    mb = MB()
    mb.quad((-12.0, -26.4, -0.5), (-12.0, -0.2, -0.5), (-12.0, -0.2, 13.5), (-12.0, -26.4, 13.5))
    mb.quad((12.0, -26.4, -0.5), (12.0, -26.4, 13.5), (12.0, -0.2, 13.5), (12.0, -0.2, -0.5))
    mb.quad((-12.0, -26.4, -0.5), (-12.0, -26.4, 13.5), (12.0, -26.4, 13.5), (12.0, -26.4, -0.5))
    ob = new_obj("House_Walls", mb.build("House_Walls", 0.25, recalc=False), A)
    add_mats(ob, M["wall"])
    so = ob.modifiers.new("Solidify", "SOLIDIFY")
    so.thickness = 0.3
    so.offset = -1.0
    reg(ob, "3 planes + Solidify", True, "客席の左右・後ろの壁", app_col(WALL_BURG))
    mb = MB()
    mb.quad((-12.0, -26.4, 13.5), (-12.0, -0.2, 13.5), (12.0, -0.2, 13.5), (12.0, -26.4, 13.5))
    ob = new_obj("House_Ceiling", mb.build("House_Ceiling", 0.25, recalc=False), A)
    add_mats(ob, M["ceil"])
    so = ob.modifiers.new("Solidify", "SOLIDIFY")
    so.thickness = 0.3
    so.offset = -1.0
    reg(ob, "plane + Solidify", True, "客席の天井", app_col(CEIL_CREAM))

    # 舞台の黒壁
    mb = MB()
    mb.quad((-11.8, 0.6, 0.9), (-11.8, 13.6, 0.9), (-11.8, 13.6, 14.0), (-11.8, 0.6, 14.0))
    mb.quad((11.8, 0.6, 0.9), (11.8, 0.6, 14.0), (11.8, 13.6, 14.0), (11.8, 13.6, 0.9))
    mb.quad((-11.8, 13.6, 0.9), (-11.8, 13.6, 14.0), (11.8, 13.6, 14.0), (11.8, 13.6, 0.9))
    ob = new_obj("Stage_Walls", mb.build("Stage_Walls", 0.25, recalc=False), A)
    add_mats(ob, M["black"])
    so = ob.modifiers.new("Solidify", "SOLIDIFY")
    so.thickness = 0.2
    so.offset = -1.0
    reg(ob, "3 planes + Solidify", True, "舞台の左右・奥の黒い壁", app_col(STAGE_BLACK))

    # 階段 (配列モディファイア)
    mb = MB()
    mb.box((0, 0, 0.375), (2.0, 0.4, 0.75))
    me_step = mb.build("Stair_Step", 0.5)
    me_step.materials.append(M["ply"])
    for nm, x, sx in (("Stairs_Stage_L", -10.0, 1.0), ("Stairs_Stage_R", 10.0, -1.0)):
        ob = new_obj(nm, me_step, A, loc=(x, -1.4, 0.0), scale=(sx, 1, 1))
        ar = ob.modifiers.new("Array", "ARRAY")
        ar.count = 3
        ar.use_relative_offset = False
        ar.use_constant_offset = True
        ar.constant_offset_displace = (0.0, -0.4, -0.25)
        reg(ob, "mesh + Array(count 3, constant offset)" + (", linked-duplicate mesh, negative X scale" if sx < 0 else ""),
            True, "舞台脇の階段", app_col(PLYWOOD), instances=3)

    # =========================================================== バルコニー
    S = C["Col_Seating"]
    # 正面の化粧板: 曲線の帯 + Solidify
    n = 41
    verts, faces = [], []
    for i in range(n):
        x = -11.0 + 22.0 * i / (n - 1)
        y = -16.4 - 0.008 * x * x
        verts.append((x, y, 4.8))
        verts.append((x, y, 7.1))
    for i in range(n - 1):
        a = 2 * i
        faces.append((a, a + 2, a + 3, a + 1))
    me = bpy.data.meshes.new("Balcony_Front")
    me.from_pydata(verts, [], faces)
    me.update()
    box_uv(me, 0.3)
    ob = new_obj("Balcony_Front", me, S)
    add_mats(ob, M["balc"])
    so = ob.modifiers.new("Solidify", "SOLIDIFY")
    so.thickness = 0.3
    bvm = ob.modifiers.new("Bevel", "BEVEL")
    bvm.width = 0.03
    reg(ob, "curved strip + Solidify + Bevel", True, "2階バルコニーの正面の化粧板", app_col(BALC_COL))
    # 段床: 配列
    mb = MB()
    mb.box((0, -17.5, 5.775), (22.0, 1.0, 1.55))
    ob = new_obj("Balcony_Tiers", mb.build("Balcony_Tiers", 0.3), S)
    add_mats(ob, M["balc"])
    ar = ob.modifiers.new("Array", "ARRAY")
    ar.count = 6
    ar.use_relative_offset = False
    ar.use_constant_offset = True
    ar.constant_offset_displace = (0.0, -1.0, 0.4)
    reg(ob, "mesh + Array(count 6, offset y/z)", True, "バルコニーの段床", app_col(BALC_COL), instances=6)
    # 手すり (金カーブ)
    pts = [(-11.0 + 22.0 * i / 40, -16.4 - 0.008 * (-11.0 + 22.0 * i / 40) ** 2 - 0.1, 7.35) for i in range(41)]
    cu = poly_curve("Balcony_Rail", pts, bevel=0.06)
    ob = new_obj("Balcony_Rail", cu, S)
    cu.materials.append(M["gold"])
    reg(ob, "CURVE with bevel_depth, procedural gold", True, "バルコニーの手すり", app_proc(GOLD))

    # =========================================================== 客席
    # 座席の元: 2 マテリアルの低ポリ
    mb = MB()
    mb.box((0, 0, 0.43), (0.46, 0.44, 0.12), 0)
    mb.box((0, -0.2, 0.80), (0.46, 0.08, 0.58), 0)
    mb.box((-0.25, 0.0, 0.62), (0.05, 0.40, 0.04), 1)
    mb.box((0.25, 0.0, 0.62), (0.05, 0.40, 0.04), 1)
    mb.box((-0.25, 0.1, 0.50), (0.04, 0.04, 0.25), 1)
    mb.box((0.25, 0.1, 0.50), (0.04, 0.04, 0.25), 1)
    mb.box((0, -0.05, 0.03), (0.30, 0.40, 0.04), 1)
    mb.cyl((0, -0.05, 0.22), 0.04, 0.36, n=10, mat=1)
    me_seat = mb.build("Seat_Proto", 1.0)
    me_seat.materials.append(M["seat"])
    me_seat.materials.append(M["seatframe"])
    ob_proto = new_obj("Seat_Proto", me_seat, S, loc=(30, 0, 0))
    reg(ob_proto, "hidden prototype mesh (2 materials) used by GN Object Info", False, "GN で並べるための座席の元。目アイコンで隠してある",
        app_img("seat_fabric.png"))

    # オーケストラ席 (GN Instance on Points + 名前付き属性で向き)
    rows, cols_ = 18, 14
    pts, yaws = [], []
    for r in range(rows):
        y0 = -4.6 - r * 0.9
        for side in (-1, 1):
            for j in range(cols_):
                x = side * (0.8 + j * 0.55)
                y = y0 + 0.012 * x * x
                z = max(0.0, (-3.2 - y) * 0.12)
                pts.append((x, y, z))
                yaws.append(math.atan2(x, 6.0 - y))
    me = bpy.data.meshes.new("Seats_Orchestra")
    me.from_pydata(pts, [], [])
    me.update()
    at = me.attributes.new("yaw", "FLOAT", "POINT")
    at.data.foreach_set("value", yaws)
    ob_so = new_obj("Seats_Orchestra", me, S)
    ng, gi, go = ng_new("GN_SeatsOrchestra")
    iop = gnode(ng, "GeometryNodeInstanceOnPoints")
    oi = gnode(ng, "GeometryNodeObjectInfo")
    oi.inputs["Object"].default_value = ob_proto
    oi.inputs["As Instance"].default_value = True
    na = gnode(ng, "GeometryNodeInputNamedAttribute", data_type="FLOAT")
    na.inputs["Name"].default_value = "yaw"
    cxyz = gnode(ng, "ShaderNodeCombineXYZ")
    e2r = gnode(ng, "FunctionNodeEulerToRotation")
    glink(ng, na.outputs["Attribute"], cxyz.inputs["Z"])
    glink(ng, cxyz.outputs["Vector"], e2r.inputs["Euler"])
    glink(ng, gi.outputs[0], iop.inputs["Points"])
    glink(ng, oi.outputs["Geometry"], iop.inputs["Instance"])
    glink(ng, e2r.outputs["Rotation"], iop.inputs["Rotation"])
    glink(ng, iop.outputs["Instances"], go.inputs[0])
    add_gn(ob_so, ng)
    reg(ob_so, "mesh points + GN Instance on Points (Object Info of hidden proto, rotation from named attribute 'yaw')", True,
        "1 階前方の座席 18 列 x 28 席。点だけのメッシュに GN が付いている", app_img("seat_fabric.png"), instances=rows * cols_ * 2)

    # バルコニー席 (GN だけ: Mesh Grid -> Set Position -> Instance on Points, ランダム回転)
    me = bpy.data.meshes.new("Seats_Balcony")
    ob_sb = new_obj("Seats_Balcony", me, S)
    ng, gi, go = ng_new("GN_SeatsBalcony")
    grid = gnode(ng, "GeometryNodeMeshGrid")
    grid.inputs["Size X"].default_value = 15.0
    grid.inputs["Size Y"].default_value = 5.0
    grid.inputs["Vertices X"].default_value = 26
    grid.inputs["Vertices Y"].default_value = 6
    pos = gnode(ng, "GeometryNodeInputPosition")
    sxyz = gnode(ng, "ShaderNodeSeparateXYZ")
    glink(ng, pos.outputs["Position"], sxyz.inputs["Vector"])
    mz = gnode(ng, "ShaderNodeMath", operation="MULTIPLY")
    mz.inputs[1].default_value = -0.4
    glink(ng, sxyz.outputs["Y"], mz.inputs[0])
    cz = gnode(ng, "ShaderNodeCombineXYZ")
    glink(ng, mz.outputs["Value"], cz.inputs["Z"])
    spos = gnode(ng, "GeometryNodeSetPosition")
    glink(ng, grid.outputs["Mesh"], spos.inputs["Geometry"])
    glink(ng, cz.outputs["Vector"], spos.inputs["Offset"])
    tr = gnode(ng, "GeometryNodeTransform")
    tr.inputs["Translation"].default_value = (0.0, -20.0, 7.55)
    glink(ng, spos.outputs["Geometry"], tr.inputs["Geometry"])
    rv = gnode(ng, "FunctionNodeRandomValue", data_type="FLOAT")
    sock(rv, "Min").default_value = -0.08
    sock(rv, "Max").default_value = 0.08
    cz2 = gnode(ng, "ShaderNodeCombineXYZ")
    glink(ng, sock(rv, "Value", "outputs"), cz2.inputs["Z"])
    e2r = gnode(ng, "FunctionNodeEulerToRotation")
    glink(ng, cz2.outputs["Vector"], e2r.inputs["Euler"])
    iop = gnode(ng, "GeometryNodeInstanceOnPoints")
    oi = gnode(ng, "GeometryNodeObjectInfo")
    oi.inputs["Object"].default_value = ob_proto
    oi.inputs["As Instance"].default_value = True
    glink(ng, tr.outputs["Geometry"], iop.inputs["Points"])
    glink(ng, oi.outputs["Geometry"], iop.inputs["Instance"])
    glink(ng, e2r.outputs["Rotation"], iop.inputs["Rotation"])
    glink(ng, iop.outputs["Instances"], go.inputs[0])
    add_gn(ob_sb, ng)
    reg(ob_sb, "empty mesh + GN (Mesh Grid -> Set Position -> Instance on Points, random yaw)", True,
        "バルコニー席 6 列 x 26 席。入力メッシュ無しで GN が全部作る", app_img("seat_fabric.png"), instances=26 * 6)

    # 後方席 (配列 + コレクションインスタンス; 元のコレクションはビューレイヤーで除外)
    mb = MB()
    # Seat_Proto と同じメッシュデータを共有 (リンク複製)
    ob_row = new_obj("SeatRow_Mesh", me_seat, C["Col_SeatRow_Source"], loc=(0, 0, 0))
    ar = ob_row.modifiers.new("Array", "ARRAY")
    ar.count = 12
    ar.use_relative_offset = False
    ar.use_constant_offset = True
    ar.constant_offset_displace = (0.55, 0.0, 0.0)
    reg(ob_row, "mesh (shares Seat_Proto mesh data) + Array(12), lives in an excluded collection", False,
        "コレクションインスタンスの元になる 1 列。除外コレクション内", app_img("seat_fabric.png"), instances=12)
    row_empties = []
    for i in range(6):
        y = -21.0 - i * 0.9
        z = (-3.2 - y) * 0.12
        for side in ("L", "R"):
            e = bpy.data.objects.new("Row_%s_%02d" % (side, i + 1), None)
            S.objects.link(e)
            e.empty_display_type = "PLAIN_AXES"
            e.empty_display_size = 0.3
            e.instance_type = "COLLECTION"
            e.instance_collection = C["Col_SeatRow_Source"]
            if side == "L":
                e.location = (-6.85, y, z)
            else:
                e.location = (6.85, y, z)
                e.scale = (-1.0, 1.0, 1.0)
            row_empties.append(e)
            reg(e, "Empty collection instance of an Array row" + (" (negative X scale = mirrored)" if side == "R" else ""), True,
                "後方席の 1 列 (12 席)。配列 + コレクションインスタンス", app_img("seat_fabric.png"), instances=12)

    # =========================================================== 緞帳・幕
    CU = C["Col_Curtains"]
    # --- 緞帳 (2 枚割り; シェイプキー + Displace)
    gl = grid_data(40, 60, -6.25, -0.05, 1.0, 10.6, y=1.0, u0=0.0, u1=0.5)
    gr = grid_data(40, 60, 0.05, 6.25, 1.0, 10.6, y=1.0, u0=0.5, u1=1.0)
    me = mesh_from_grids("緞帳_Main", [gl, gr])
    ob_cm = new_obj("緞帳_Main", me, CU)
    add_mats(ob_cm, M["curtain"])
    ob_cm.shape_key_add(name="Basis", from_mix=False)
    sk = ob_cm.shape_key_add(name="Gathered", from_mix=False)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).copy()
    new = co.copy()
    left = co[:, 0] < 0
    sidx = np.where(left, (co[:, 0] + 6.25) / 6.2, (6.25 - co[:, 0]) / 6.2)
    sidx = np.clip(sidx, 0, 1)
    vv = (co[:, 2] - 1.0) / 9.6
    new[:, 0] = np.where(left, -6.25 + (co[:, 0] + 6.25) * 0.32, 6.25 - (6.25 - co[:, 0]) * 0.32)
    new[:, 2] = co[:, 2] + (1 - vv) * (0.4 + 2.4 * sidx ** 2)
    new[:, 1] = co[:, 1] - 0.35 * np.sin(np.pi * sidx)
    sk.data.foreach_set("co", new.reshape(-1))
    sk.value = 0.8
    tex_fold = bpy.data.textures.new("Tex_CurtainFold", "IMAGE")
    tex_fold.image = I["fold"]
    tex_fold.extension = "REPEAT"
    tex_fold.repeat_x = 14
    tex_fold.repeat_y = 1
    dm = ob_cm.modifiers.new("Folds", "DISPLACE")
    dm.texture = tex_fold
    dm.texture_coords = "UV"
    dm.direction = "Y"
    dm.strength = 0.18
    dm.mid_level = 0.5
    reg(ob_cm, "mesh (2 panels) + shape key 'Gathered' value 0.8 + Displace(image texture, UV)", True,
        "メインの緞帳 (名前が日本語)。シェイプキーで左右に寄せ、Displace でひだを付けた結果が見た目", app_img("curtain_red.png"))

    # --- 袖幕 L: Cloth (シミュレーション結果を保持)
    me = grid_mesh("Curtain_Leg_L", 16, 40, -9.6, -6.6, 1.1, 9.4, y=3.0)
    ob_lg = new_obj("Curtain_Leg_L", me, CU)
    add_mats(ob_lg, M["leg"])
    vg = ob_lg.vertex_groups.new(name="Pin")
    top_idx = [i for i, v in enumerate(me.vertices) if v.co.z > 9.39]
    vg.add(top_idx, 1.0, "REPLACE")
    cl = ob_lg.modifiers.new("Cloth", "CLOTH")
    cs = cl.settings
    cs.quality = 6
    cs.mass = 0.25
    cs.tension_stiffness = 15.0
    cs.compression_stiffness = 15.0
    cs.bending_stiffness = 0.8
    cs.air_damping = 1.0
    cs.vertex_group_mass = "Pin"
    cs.pin_stiffness = 1.0
    cl.collision_settings.use_collision = False
    cl.collision_settings.use_self_collision = False
    cl.point_cache.frame_start = 1
    cl.point_cache.frame_end = 50
    reg(ob_lg, "mesh + Cloth modifier (pinned top vertex group, wind, cache stepped to frame %d)" % FRAME_NOW, True,
        "左の袖幕。Cloth シミュレーションの結果の形を持つ (フレーム %d)" % FRAME_NOW, app_col(LEG_RED))

    # --- 袖幕 R: シェイプキー + Displace
    me = grid_mesh("Curtain_Leg_R", 16, 40, 6.6, 9.6, 1.1, 9.4, y=3.0)
    ob_lr = new_obj("Curtain_Leg_R", me, CU)
    add_mats(ob_lr, M["leg"])
    ob_lr.shape_key_add(name="Basis", from_mix=False)
    sk = ob_lr.shape_key_add(name="Billow", from_mix=False)
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3).copy()
    new = co.copy()
    new[:, 1] = co[:, 1] - 0.6 * np.sin(np.pi * (co[:, 0] - 6.6) / 3.0) * (0.3 + 0.7 * (co[:, 2] - 1.1) / 8.3)
    new[:, 0] = co[:, 0] - 0.25 * np.sin(np.pi * (co[:, 2] - 1.1) / 8.3)
    sk.data.foreach_set("co", new.reshape(-1))
    sk.value = 0.7
    dm = ob_lr.modifiers.new("Folds", "DISPLACE")
    dm.texture = tex_fold
    dm.texture_coords = "UV"
    dm.direction = "Y"
    dm.strength = 0.12
    reg(ob_lr, "mesh + shape key 'Billow' value 0.7 + Displace(image texture)", True, "右の袖幕", app_col(LEG_RED))

    # 風 (Cloth と紙吹雪に効く)  ※フォースフィールドは operator でしか作れない
    bpy.ops.object.effector_add(type="WIND", location=(-8.2, 8.0, 5.0), rotation=(math.pi / 2, 0, 0))
    wind = bpy.context.active_object
    wind.name = "Wind_Backstage"
    for c_ in list(wind.users_collection):
        c_.objects.unlink(wind)
    C["Col_Scenery"].objects.link(wind)
    wind.field.strength = 18.0
    wind.field.flow = 0.0
    reg(wind, "Empty with Wind force field", False, "風 (幕と紙吹雪に作用)。ジオメトリ無しの Empty")

    # =========================================================== 吊りバトン・照明
    R = C["Col_Rigging"]
    rigs = []
    for i, (y, z) in enumerate(((2.0, 11.0), (5.0, 10.5), (8.0, 10.2)), start=1):
        e = bpy.data.objects.new("Batten_Rig_%d" % i, None)
        R.objects.link(e)
        e.empty_display_type = "ARROWS"
        e.location = (0, y, z)
        rigs.append(e)
        reg(e, "Empty used as parent" + (", animated Z (fcurve)" if i == 1 else ""), False, "吊りバトンの親 Empty (ジオメトリ無し)")
    rig1 = rigs[0]
    rig1["lift"] = 1.0
    try:
        bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"   # この実行中だけ (userpref は保存しない)
    except Exception:
        pass
    rig1.location.z = 11.0
    rig1.keyframe_insert("location", index=2, frame=1)
    rig1.location.z = 9.0
    rig1.keyframe_insert("location", index=2, frame=50)
    rig1.location.z = 11.0
    for i, rg in enumerate(rigs, start=1):
        cu = poly_curve("Batten_Pipe_%d" % i, [(-9.0, 0, 0), (9.0, 0, 0)], bevel=0.07)
        ob = new_obj("Batten_Pipe_%d" % i, cu, R, parent=rg)
        cu.materials.append(M["steel"])
        reg(ob, "CURVE with bevel_depth, parented to animated/rig Empty", True, "吊りバトンのパイプ", app_col(STEEL))
        # 照明器具: Array
        mb = MB()
        mb.cyl((0, 0, 0), 0.15, 0.45, n=14, axis="Y")
        mb.box((0, 0, 0.2), (0.08, 0.5, 0.25))
        ob = new_obj("Lamp_Row_%d" % i, mb.build("Lamp_Row_%d" % i, 0.5), R, loc=(-7.7, 0.55, -0.4), parent=rg)
        add_mats(ob, M["steel"])
        ar = ob.modifiers.new("Array", "ARRAY")
        ar.count = 8
        ar.use_relative_offset = False
        ar.use_constant_offset = True
        ar.constant_offset_displace = (2.2, 0, 0)
        reg(ob, "mesh + Array(8), parented to rig Empty", True, "バトンに吊った照明器具 8 台", app_col(STEEL), instances=8)

    # 一文字幕 3 枚: 親付き / リンク複製 + オブジェクト側マテリアル / Wave
    me_b = grid_mesh("BorderMesh", 60, 8, -9.0, 9.0, -1.6, 0.0, y=0.0)
    me_b.materials.append(M["stripe"])
    ob_b1 = new_obj("Curtain_Border_1", me_b, CU, parent=rigs[0])
    dm = ob_b1.modifiers.new("Folds", "DISPLACE")
    dm.texture = tex_fold
    dm.texture_coords = "UV"
    dm.direction = "Y"
    dm.strength = 0.1
    reg(ob_b1, "mesh + Displace, child of animated Empty", True, "一文字幕 1 (親の Empty が上下にアニメーション)", app_img("curtain_stripe.png"))
    ob_b2 = new_obj("Curtain_Border_2", me_b, CU, scale=(0.8, 1.0, 1.0), parent=rigs[1])
    ob_b2.material_slots[0].link = "OBJECT"
    ob_b2.material_slots[0].material = M["navy"]
    dm = ob_b2.modifiers.new("Folds", "DISPLACE")
    dm.texture = tex_fold
    dm.texture_coords = "UV"
    dm.direction = "Y"
    dm.strength = 0.1
    reg(ob_b2, "mesh shared with Border_1 (linked duplicate), slot link=OBJECT overrides material, X scale 0.8", True,
        "一文字幕 2。メッシュは幕 1 と共有だが、マテリアルはオブジェクト側スロットで紺色に差し替えている", app_col(NAVY))
    me_b3 = grid_mesh("BorderMesh3", 60, 8, -9.0, 9.0, -1.6, 0.0, y=0.0)
    me_b3.materials.append(M["stripe"])
    ob_b3 = new_obj("Curtain_Border_3", me_b3, CU, parent=rigs[2])
    wv = ob_b3.modifiers.new("Wave", "WAVE")
    wv.use_x = True
    wv.use_y = False
    wv.use_normal = True
    wv.height = 0.12
    wv.width = 1.2
    wv.narrowness = 3.0
    wv.speed = 0.08
    reg(ob_b3, "mesh + Wave modifier (animated by frame), child of Empty", True, "一文字幕 3 (Wave でゆらぎ)", app_img("curtain_stripe.png"))

    # 幕の上の飾り (アーチに沿った Valance): Solidify + Wave
    verts, faces, uvs = [], [], []
    nth, nr = 60, 4
    for k in range(nth + 1):
        th = math.radians(20 + 140 * k / nth)
        scal = 0.35 * abs(math.sin(th * 8.0))
        for j in range(nr + 1):
            rr = 5.95 - (0.9 + scal) * j / nr
            verts.append((rr * math.cos(th), -0.55, 4.5 + rr * math.sin(th)))
    for k in range(nth):
        for j in range(nr):
            a = k * (nr + 1) + j
            faces.append((a, a + 1, a + nr + 2, a + nr + 1))
    me = bpy.data.meshes.new("Curtain_Valance")
    me.from_pydata(verts, [], faces)
    me.update()
    box_uv(me, 0.3)
    ob_val = new_obj("Curtain_Valance", me, CU)
    add_mats(ob_val, M["stripe"])
    so = ob_val.modifiers.new("Solidify", "SOLIDIFY")
    so.thickness = 0.04
    reg(ob_val, "mesh strip along arch + Solidify", True, "アーチに沿った飾り幕 (ヴァランス)", app_img("curtain_stripe.png"))

    # 房飾り: CURVES (ヘアカーブ)
    hc = bpy.data.hair_curves.new("Tassels_Gold")
    nstr = 40
    hc.add_curves([4] * nstr)
    pos_ = []
    for k in range(nstr):
        th = math.radians(28 + 124 * k / (nstr - 1))
        rx, rz = 5.95 * math.cos(th), 4.5 + 5.95 * math.sin(th) - 0.95
        for j in range(4):
            pos_.extend((rx, -0.6, rz - 0.18 * j))
    hc.points.foreach_set("position", pos_)
    try:
        ra = hc.attributes.new("radius", "FLOAT", "POINT")
        ra.data.foreach_set("value", [0.018 - 0.003 * (i % 4) for i in range(nstr * 4)])
    except Exception as ex:
        NOTES.append("hair radius attribute: %r" % ex)
    hc.materials.append(M["gold"])
    ob = new_obj("Tassels_Gold", hc, CU)
    reg(ob, "CURVES (hair curves object), procedural gold", True, "飾り幕の金の房 (ヘアカーブ 40 本)", app_proc(GOLD), instances=nstr)

    # =========================================================== シャンデリア (ドライバー + GN の粒)
    ch_root = bpy.data.objects.new("Chandelier_Root", None)
    R.objects.link(ch_root)
    ch_root.empty_display_type = "SPHERE"
    ch_root.location = (0, -5.0, 7.0)
    fcv = ch_root.driver_add("location", 2)
    drv = fcv.driver
    drv.type = "SCRIPTED"
    drv.expression = "9.6 - lift"
    var = drv.variables.new()
    var.name = "lift"
    var.type = "SINGLE_PROP"
    var.targets[0].id = rig1
    var.targets[0].data_path = '["lift"]'
    reg(ch_root, "Empty parent with driver on location Z (expression, custom property of Batten_Rig_1)", False,
        "シャンデリアの親 Empty。ドライバーで高さが決まる")
    rings = []
    for k, (rad, zz) in enumerate(((0.95, 0.0), (0.70, -0.4), (0.45, -0.8))):
        rings.append((rad, zz))
    cu = bpy.data.curves.new("Chandelier_Frame", "CURVE")
    cu.dimensions = "3D"
    for rad, zz in rings:
        sp_ = cu.splines.new("POLY")
        sp_.points.add(31)
        for i in range(32):
            a = 2 * math.pi * i / 32
            sp_.points[i].co = (rad * math.cos(a), rad * math.sin(a), zz, 1.0)
        sp_.use_cyclic_u = True
    cu.bevel_depth = 0.03
    cu.materials.append(M["gold"])
    ob = new_obj("Chandelier_Frame", cu, R, parent=ch_root)
    reg(ob, "CURVE with 3 cyclic splines + bevel_depth, parented to driver Empty", True, "シャンデリアの金の輪", app_proc(GOLD))
    cu = poly_curve("Chandelier_Chain", [(0, 0, 0.0), (0, 0, 3.8)], bevel=0.015)
    cu.materials.append(M["steel"])
    ob = new_obj("Chandelier_Chain", cu, R, parent=ch_root)
    reg(ob, "CURVE (line) with bevel_depth", True, "シャンデリアの吊り鎖", app_col(STEEL))
    bm0 = bmesh.new()
    try:
        bmesh.ops.create_uvsphere(bm0, u_segments=40, v_segments=20, radius=0.85)
    except TypeError:
        bmesh.ops.create_uvsphere(bm0, u_segments=40, v_segments=20, diameter=0.85)
    me = bpy.data.meshes.new("Chandelier_Beads")
    bm0.to_mesh(me)
    bm0.free()
    ob_cb = new_obj("Chandelier_Beads", me, R, loc=(0, 0, -0.55), scale=(1.0, 1.0, 0.9), parent=ch_root)
    ng, gi, go = ng_new("GN_ChandelierBeads")
    ico = gnode(ng, "GeometryNodeMeshIcoSphere")
    ico.inputs["Radius"].default_value = 0.035
    ico.inputs["Subdivisions"].default_value = 2
    smat = gnode(ng, "GeometryNodeSetMaterial")
    smat.inputs["Material"].default_value = M["glass"]
    glink(ng, ico.outputs["Mesh"], smat.inputs["Geometry"])
    rv = gnode(ng, "FunctionNodeRandomValue", data_type="FLOAT")
    sock(rv, "Min").default_value = 0.6
    sock(rv, "Max").default_value = 1.5
    iop = gnode(ng, "GeometryNodeInstanceOnPoints")
    glink(ng, gi.outputs[0], iop.inputs["Points"])
    glink(ng, smat.outputs["Geometry"], iop.inputs["Instance"])
    glink(ng, sock(rv, "Value", "outputs"), iop.inputs["Scale"])
    glink(ng, iop.outputs["Instances"], go.inputs[0])
    add_gn(ob_cb, ng)
    nbeads = 40 * 19 + 2
    reg(ob_cb, "UV sphere points + GN Instance on Points (ico sphere, material set inside GN, random scale), parented to driver Empty",
        True, "ガラス粒 %d 個のシャンデリア。マテリアルは GN の Set Material (オブジェクトのスロットは空)" % nbeads,
        app_tr(0.3, GLASS), instances=nbeads)

    # スポットライト (Track To 拘束)
    L = C["Col_Lights"]
    target = bpy.data.objects.new("Spot_Target", None)
    R.objects.link(target)
    target.empty_display_type = "SPHERE"
    target.location = (0, 6.0, 1.2)
    reg(target, "Empty (Track To target)", False, "スポットの狙い先 (ジオメトリ無し)")
    spot_i = 0
    for i, rg in enumerate(rigs, start=1):
        for sx in (-3.5, 3.5):
            spot_i += 1
            ld = bpy.data.lights.new("Spot_%d" % spot_i, "SPOT")
            ld.energy = 5000
            ld.spot_size = math.radians(48)
            ld.spot_blend = 0.4
            ld.color = (1.0, 0.92, 0.80)
            lo = new_obj("Spot_%d" % spot_i, ld, R, loc=(sx, 0.55, -0.5), parent=rg)
            tc = lo.constraints.new("TRACK_TO")
            tc.target = target
            tc.track_axis = "TRACK_NEGATIVE_Z"
            tc.up_axis = "UP_Y"
            reg(lo, "SPOT light, Track To constraint", False, "舞台を照らすスポットライト")

    for nm, kind, en, loc, size in (("House_Fill", "AREA", 6000, (0, -8.0, 12.3), 10.0), ("Stage_Fill", "AREA", 9000, (0, 6.5, 13.0), 12.0)):
        ld = bpy.data.lights.new(nm, kind)
        ld.energy = en
        ld.size = size
        lo = new_obj(nm, ld, L, loc=loc, rot=(0, 0, 0))
        reg(lo, "AREA light", False, "全体を明るくする面光源")

    # =========================================================== 書き割り・小道具
    SCN = C["Col_Scenery"]
    ob = new_obj("Backdrop_Sky", grid_mesh("Backdrop_Sky", 1, 1, -9.5, 9.5, 1.0, 13.0, y=13.0), SCN)
    add_mats(ob, M["sky"])
    reg(ob, "plane, 4096x2048 image", True, "舞台奥の背景画 (4096 px)", app_img("backdrop_sky_4096.png"))

    me_tree = grid_mesh("Flat_Tree_Mesh", 1, 1, -1.6, 1.6, 0.0, 4.8, y=0.0)
    me_tree.materials.append(M["tree"])
    ob = new_obj("Flat_Tree_A", me_tree, SCN, loc=(-5.5, 9.0, 1.0))
    reg(ob, "plane with alpha-cutout image (HASHED/DITHERED)", True, "木の書き割り A (アルファで切り抜き)", app_alpha("flat_tree.png"))
    ob = new_obj("Flat_Tree_B", me_tree, SCN, loc=(4.8, 7.4, 1.0), scale=(0.8, 1.0, 0.8), rot=(0, 0, math.radians(8)))
    reg(ob, "plane (linked duplicate of Flat_Tree_A mesh), scaled and rotated", True, "木の書き割り B (A とメッシュ共有)", app_alpha("flat_tree.png"))
    me_house = grid_mesh("Flat_House_Mesh", 1, 1, -2.2, 2.2, 0.0, 3.3, y=0.0)
    me_house.materials.append(M["house"])
    ob = new_obj("Flat_House_C", me_house, SCN, loc=(0.5, 10.5, 1.0))
    reg(ob, "plane with alpha-cutout image", True, "家の書き割り", app_alpha("flat_house.png"))

    # 小道具: Copy Location + Limit Location
    mk = bpy.data.objects.new("Marker_Table", None)
    SCN.objects.link(mk)
    mk.location = (2.0, 4.0, 1.0)
    reg(mk, "Empty marker (target of Copy Location)", False, "テーブル位置の目印 (ジオメトリ無し)")
    mb = MB()
    mb.box((0, 0, 0.75), (1.4, 0.8, 0.06))
    for sx_ in (-0.6, 0.6):
        for sy_ in (-0.32, 0.32):
            mb.box((sx_, sy_, 0.37), (0.06, 0.06, 0.74))
    ob = new_obj("Prop_Table", mb.build("Prop_Table", 1.0), SCN, loc=(0.4, 0.2, -0.3))
    add_mats(ob, M["prop"])
    cc = ob.constraints.new("COPY_LOCATION")
    cc.target = mk
    cc.use_offset = True
    lc_ = ob.constraints.new("LIMIT_LOCATION")
    lc_.use_min_z = True
    lc_.min_z = 1.0
    lc_.owner_space = "WORLD"
    reg(ob, "mesh + Copy Location(offset) + Limit Location constraints", True, "テーブル。位置は拘束の評価結果", app_col(PROP_BROWN))
    mkc = bpy.data.objects.new("Marker_Chair", None)
    SCN.objects.link(mkc)
    mkc.location = (-2.2, 3.0, 1.0)
    mkc.rotation_euler = (0, 0, math.radians(40))
    reg(mkc, "Empty, parent of Prop_Chair", False, "椅子の親 Empty (ジオメトリ無し)")
    mb = MB()
    mb.box((0, 0, 0.45), (0.45, 0.45, 0.06))
    mb.box((0, -0.2, 0.75), (0.45, 0.05, 0.55))
    for sx_ in (-0.2, 0.2):
        for sy_ in (-0.2, 0.2):
            mb.box((sx_, sy_, 0.22), (0.04, 0.04, 0.44))
    ob = new_obj("Prop_Chair", mb.build("Prop_Chair", 1.0), SCN, parent=mkc)
    add_mats(ob, M["chair"])
    reg(ob, "mesh parented to a rotated Empty", True, "椅子 (親の Empty が 40 度回っている)", app_col(CHAIR_BLUE))

    # 紙吹雪: パーティクルのオブジェクトインスタンス、エミッタ描画オフ
    mb = MB()
    mb.box((0, 0, 0), (0.14, 0.09, 0.012))
    ob_cp = new_obj("Confetti_Piece", mb.build("Confetti_Piece", 1.0), SCN, loc=(40, 0, 0))
    add_mats(ob_cp, M["confetti"])
    reg(ob_cp, "particle instance object, hidden (eye)", False, "紙吹雪 1 枚の元オブジェクト。目アイコンで隠してある", app_col(CONFETTI))
    mb = MB()
    mb.box((0, 4.5, 10.8), (6.0, 3.0, 0.04))
    ob_em = new_obj("Confetti_Emitter", mb.build("Confetti_Emitter", 1.0), SCN)
    add_mats(ob_em, M["black"])
    pm = ob_em.modifiers.new("Confetti", "PARTICLE_SYSTEM")
    psys = ob_em.particle_systems[0]
    st = psys.settings
    st.name = "Confetti_Settings"
    st.count = 160
    st.frame_start = 1
    st.frame_end = 20
    st.lifetime = 90
    st.emit_from = "FACE"
    st.render_type = "OBJECT"
    st.instance_object = ob_cp
    st.particle_size = 1.0
    ob_em.show_instancer_for_render = False        # パーティクルの「エミッタを描画」オフ (レンダー)
    st.normal_factor = 0.0
    st.effector_weights.gravity = 0.15
    reg(ob_em, "mesh emitter + particle system (object instance), 'Render Emitter' OFF", False,
        "紙吹雪の発生元。「エミッタを描画」がオフなのでこのメッシュ自体は写らない (粒は写る: notes 参照)", instances=160)

    # =========================================================== 看板 (発光 + テキスト)
    SG = C["Col_Signs"]
    for nm, x in (("L", -9.8), ("R", 9.8)):
        mb = MB()
        mb.box((x, -0.35, 3.2), (0.9, 0.1, 0.32))
        ob = new_obj("Exit_Sign_%s" % nm, mb.build("Exit_Sign_%s" % nm, 1.0), SG)
        add_mats(ob, M["exit"])
        reg(ob, "mesh with Emission shader", True, "非常口の看板 (発光)", app_emis(EXIT_GREEN))
        tcu = bpy.data.curves.new("Exit_Text_%s" % nm, "FONT")
        tcu.body = "EXIT"
        tcu.size = 0.2
        tcu.extrude = 0.01
        tcu.align_x = "CENTER"
        tcu.align_y = "CENTER"
        tcu.materials.append(M["exit_text"])
        ob = new_obj("Exit_Text_%s" % nm, tcu, SG, loc=(x, -0.43, 3.2), rot=(math.pi / 2, 0, 0))
        reg(ob, "FONT with Principled emission", True, "非常口の看板の文字 (白く発光)", app_emis(WHITE))

    # =========================================================== 舞台監督のガイド・非表示まわり
    G = C["Col_Guides"]
    mb = MB()
    for (gx, gy) in ((-3, 3), (0, 3), (3, 3), (-3, 7), (0, 7), (3, 7)):
        mb.box((gx, gy, 1.01), (0.5, 0.06, 0.01))
        mb.box((gx, gy, 1.01), (0.06, 0.5, 0.01))
    ob = new_obj("Guide_Spike_Marks", mb.build("Guide_Spike_Marks", 1.0), G)
    add_mats(ob, M["guide"])
    reg(ob, "mesh in collection hidden by layer-collection eye icon (Show layer)", False, "舞台監督用のバミリ (Show レイヤーでコレクションを非表示)",
        app_col((0.1, 1.0, 1.0)))
    cu = poly_curve("Guide_Sightline", [(0, -12.0, 3.5), (0, 6.0, 1.2)], bevel=0.0)
    ob = new_obj("Guide_Sightline", cu, G)
    reg(ob, "CURVE (no geometry) in hidden guide collection", False, "客席から舞台への視線ガイド")
    mb = MB()
    mb.box((-3.0, 4.0, 1.3), (0.6, 0.6, 0.6))
    ob = new_obj("Guide_Marker_Box", mb.build("Guide_Marker_Box", 1.0), SCN)
    ob.display_type = "WIRE"
    add_mats(ob, M["guide"])
    reg(ob, "mesh with display_type=WIRE but render enabled (ambiguous)", True,
        "ワイヤー表示のガイド箱。表示タイプはビューポートだけの設定でレンダーには写るので true とした (曖昧: notes 参照)", app_col((0.1, 1.0, 1.0)))
    mb = MB()
    mb.quad((6.0, 8.0, 2.0), (7.0, 8.0, 2.0), (7.0, 8.0, 3.0), (6.0, 8.0, 3.0))
    ob = new_obj("Holdout_Patch", mb.build("Holdout_Patch", 1.0, recalc=False), SCN)
    ob.is_holdout = True
    add_mats(ob, M["card"])
    reg(ob, "plane with is_holdout=True (ambiguous)", False,
        "ホールドアウト設定の板。ビューポートには見えるがレンダーでは穴 (透明) になるので false とした (曖昧: notes 参照)")
    mb = MB()
    mb.quad((-6.0, -4.0, 12.8), (6.0, -4.0, 12.8), (6.0, -12.0, 12.8), (-6.0, -12.0, 12.8))
    ob = new_obj("Light_Bounce_Card", mb.build("Light_Bounce_Card", 1.0, recalc=False), SCN)
    ob.visible_camera = False
    add_mats(ob, M["card"])
    reg(ob, "plane with ray visibility: camera OFF (shadow/glossy ON)", False, "レイの可視性でカメラから見えない反射板")
    BK = C["Col_Backstage"]
    mb = MB()
    mb.box((-10.3, 10.0, 1.4), (2.4, 2.4, 0.8))
    ob = new_obj("Backstage_Platform", mb.build("Backstage_Platform", 1.0), BK)
    add_mats(ob, M["ply"])
    reg(ob, "mesh in collection with render OFF (camera icon)", False, "袖の足場。コレクションのカメラアイコンが切れていてレンダーに写らない",
        app_col(PLYWOOD))
    mb = MB()
    mb.box((-10.3, 10.0, 2.3), (1.4, 0.8, 1.0))
    ob = new_obj("Stage_Manager_Desk", mb.build("Stage_Manager_Desk", 1.0), BK)
    add_mats(ob, M["prop"])
    reg(ob, "mesh in collection with render OFF", False, "舞台監督の机 (同じコレクション)", app_col(PROP_BROWN))

    # リハーサル専用 / 本番専用 (ビューレイヤー別)
    mb = MB()
    mb.box((-1.0, 5.0, 1.5), (1.0, 1.0, 1.0))
    mb.box((1.2, 6.0, 1.4), (1.4, 0.8, 0.8))
    mb.box((3.0, 5.0, 1.3), (0.6, 0.6, 0.6))
    ob = new_obj("Rehearsal_Boxes", mb.build("Rehearsal_Boxes", 1.0), C["Col_Rehearsal_Set"])
    add_mats(ob, M["ply"])
    reg(ob, "mesh in collection excluded in 'Show' view layer, enabled in 'Rehearsal'", False,
        "稽古用の箱。開いたときのビューレイヤー(Show)では除外コレクション内", app_col(PLYWOOD))
    mb = MB()
    for fx in (-3.6, 3.6):
        mb.cyl((fx, 1.8, 1.25), 0.18, 0.5, n=10, axis="Z")
    me = mb.build("Show_Flowers", 1.0)
    ob = new_obj("Show_Flowers", me, C["Col_Show_Dressing"])
    add_mats(ob, M["pink"])
    reg(ob, "mesh in collection excluded in 'Rehearsal' view layer, enabled in 'Show'", True,
        "本番用の花。開いたときのビューレイヤー(Show)で有効", app_col(PINK))

    # どこにも繋がっていないもの
    mb = MB()
    mb.box((0, 0, 1.0), (1.0, 1.0, 2.0))
    ob = bpy.data.objects.new("Orphan_Statue", mb.build("Orphan_Statue", 1.0))
    ob.use_fake_user = True
    ob.location = (-2.0, 2.0, 1.0)
    reg(ob, "object not linked to any collection/scene (fake user only)", False, "どのシーンにも置かれていない像 (fake user で残っているだけ)")
    mb = MB()
    mb.box((0, 0, 0.5), (0.8, 0.8, 1.0))
    ob = bpy.data.objects.new("Unlinked_Collection_Prop", mb.build("Unlinked_Collection_Prop", 1.0))
    C_unlinked.objects.link(ob)
    ob.location = (2.0, 2.0, 1.0)
    reg(ob, "object in a collection that no scene links", False, "どのシーンにも繋がっていないコレクション内の小物")

    # 別シーン (Layout_B) にしかないもの
    mb = MB()
    mb.box((0, 5.0, 0.85), (20.0, 12.0, 0.3))
    ob = new_obj("Alt_Stage_Floor", mb.build("Alt_Stage_Floor", 0.25), C_alt)
    add_mats(ob, M["alt"])
    reg(ob, "mesh only in scene Layout_B", False, "別案の舞台床 (別シーンにだけある)", app_col((0.2, 0.5, 0.3)))
    me_alt = me_seat
    ob = new_obj("Alt_Seats", me_alt, C_alt, loc=(-4.0, -6.0, 0.0))
    ar = ob.modifiers.new("ArrayX", "ARRAY")
    ar.count = 10
    ar.use_relative_offset = False
    ar.use_constant_offset = True
    ar.constant_offset_displace = (0.6, 0, 0)
    ar2 = ob.modifiers.new("ArrayY", "ARRAY")
    ar2.count = 8
    ar2.use_relative_offset = False
    ar2.use_constant_offset = True
    ar2.constant_offset_displace = (0, -0.9, 0.1)
    reg(ob, "mesh with 2 Arrays, only in scene Layout_B", False, "別案の座席ブロック (別シーン)", app_img("seat_fabric.png"), instances=80)
    me = grid_mesh("Alt_Curtain", 20, 20, -5.0, 5.0, 1.0, 9.0, y=2.0)
    ob = new_obj("Alt_Curtain", me, C_alt)
    add_mats(ob, M["leg"])
    reg(ob, "plane only in scene Layout_B", False, "別案の幕 (別シーン)", app_col(LEG_RED))
    cam_alt_d = bpy.data.cameras.new("Cam_Alt")
    cam_alt = new_obj("Cam_Alt", cam_alt_d, C_alt, loc=(0, -10, 3))
    look_at(cam_alt, (0, 5, 3))
    sc_alt.camera = cam_alt
    reg(cam_alt, "camera of scene Layout_B", False, "別シーンのカメラ")
    ld = bpy.data.lights.new("Alt_Sun", "SUN")
    lo = new_obj("Alt_Sun", ld, C_alt, rot=(math.radians(50), 0, math.radians(30)))
    reg(lo, "sun light only in scene Layout_B", False, "別シーンのライト")

    # =========================================================== カメラ
    cam_d = bpy.data.cameras.new("Cam_Audience")
    cam_d.lens = 18
    cam = new_obj("Cam_Audience", cam_d, sc.collection, loc=(0.0, -15.6, 4.6))
    look_at(cam, (0.0, 3.0, 5.2))
    sc.camera = cam
    reg(cam, "camera (scene camera of the active scene)", False, "客席から撮るカメラ")
    cam2_d = bpy.data.cameras.new("Cam_Balcony_View")
    cam2_d.lens = 22
    cam2 = new_obj("Cam_Balcony_View", cam2_d, C["Col_Cameras"], loc=(0.0, 4.0, 4.5))
    look_at(cam2, (0.0, -14.0, 4.5))
    reg(cam2, "camera (not the scene camera)", False, "舞台から客席を見るカメラ (シーンカメラではない)")

    # =========================================================== 非表示・除外の設定 (ビューレイヤーごと)
    for vl in (vl_sh, vl_re):
        for o_ in (ob_proto, ob_prof, ob_cp):
            o_.hide_set(True, view_layer=vl)
        ob_pc.hide_set(True, view_layer=vl)
        lc = find_lc(vl.layer_collection, "Col_SeatRow_Source")
        lc.exclude = True
    # Show: ガイド非表示 (コレクションの目), リハーサル用は除外
    find_lc(vl_sh.layer_collection, "Col_Guides").hide_viewport = True
    find_lc(vl_sh.layer_collection, "Col_Rehearsal_Set").exclude = True
    # Rehearsal: ガイドは見える, 本番用の花は除外, 緞帳のコレクションも除外 (本番とは別の見え方)
    find_lc(vl_re.layer_collection, "Col_Show_Dressing").exclude = True
    find_lc(vl_re.layer_collection, "Col_Signs").exclude = True

    # =========================================================== シーン設定
    for s in (sc, sc_alt):
        s.render.resolution_x = 960
        s.render.resolution_y = 540
        s.render.resolution_percentage = 100
        s.frame_start = 1
        s.frame_end = 50
    # Cloth のキャッシュを 1..FRAME_NOW まで順に回して作る
    WIN.scene = sc
    WIN.view_layer = vl_sh
    for f in range(1, FRAME_NOW + 1):
        sc.frame_set(f)
    sc.frame_set(FRAME_NOW)
    # 風が弱いと袖幕が動かないので、結果を見て強さを決めるための情報を残す
    NOTES.append("Cloth / パーティクルはフレーム 1 から %d まで順に再生してキャッシュを作り、フレーム %d で保存している" % (FRAME_NOW, FRAME_NOW))
    return I, M


# ===================================================================== 測定
GEOM_TYPES = {"MESH", "CURVE", "FONT", "CURVES", "SURFACE", "META", "POINTCLOUD", "VOLUME", "GREASEPENCIL"}


def eval_points(o_eval, mat):
    """評価済みオブジェクトの頂点をワールド座標にして (Nx3, 頂点数) を返す"""
    if o_eval.type == "CURVES":
        bb = [mat @ Vector(c) for c in o_eval.bound_box]
        a = np.array([[v.x, v.y, v.z] for v in bb], np.float64)
        return a, len(o_eval.data.points)
    try:
        me = o_eval.to_mesh()
    except Exception:
        me = None
    if me is None or len(me.vertices) == 0:
        if me is not None:
            o_eval.to_mesh_clear()
        return None, 0
    n = len(me.vertices)
    arr = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", arr)
    arr = arr.reshape(n, 3).astype(np.float64)
    m = np.array(mat, np.float64)
    # numpy 1.24 (macOS arm64) の matmul が偽の浮動小数警告を出すので、要素ごとの積和で計算する
    P = arr[:, 0:1] * m[:3, 0] + arr[:, 1:2] * m[:3, 1] + arr[:, 2:3] * m[:3, 2] + m[:3, 3]
    o_eval.to_mesh_clear()
    return P, n


def measure(scene_objs_only=None):
    """現在のシーン・ビューレイヤーの評価済み depsgraph から全オブジェクトを測る"""
    dg = bpy.context.evaluated_depsgraph_get()
    pts = defaultdict(list)
    vcount = defaultdict(int)
    icount = defaultdict(int)
    seen = set()
    for di in dg.object_instances:
        o = di.object
        if di.is_instance:
            par = di.parent.original.name if di.parent is not None else None
            if par is None:
                continue
            if di.particle_system is not None:
                icount[par + "#particles"] += 1
                continue
            if o.type not in GEOM_TYPES:
                continue
            P, n = eval_points(o, di.matrix_world)
            icount[par] += 1
            if P is not None:
                pts[par].append(P)
                vcount[par] += n
        else:
            if o.type in ("LIGHT", "CAMERA") or o.type not in GEOM_TYPES:
                # 位置だけ
                nm = o.original.name
                pts[nm + "#loc"].append(np.array([list(o.matrix_world.translation)], np.float64))
                seen.add(nm)
                continue
            nm = o.original.name
            seen.add(nm)
            P, n = eval_points(o, o.matrix_world)
            if P is not None:
                pts[nm].append(P)
                vcount[nm] += n
            pts[nm + "#loc"].append(np.array([list(o.matrix_world.translation)], np.float64))
    out = {}
    for nm in seen:
        arrs = pts.get(nm)
        if arrs:
            P = np.concatenate(arrs, 0)
            lo, hi = P.min(0), P.max(0)
        else:
            loc = pts[nm + "#loc"][0][0]
            lo = hi = loc
        out[nm] = dict(center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), verts=int(vcount.get(nm, 0)),
                       instances=int(icount.get(nm, 0)), evaluated=True)
    # インスタンサーだけ (collection instance の Empty 等) は seen に入っているのでここで統合済み
    return out


def raw_measure(ob):
    """評価できないオブジェクト用: 生の bound_box × matrix_world"""
    mat = ob.matrix_basis if ob.parent is None else ob.matrix_world
    try:
        bb = [mat @ Vector(c) for c in ob.bound_box]
        P = np.array([[v.x, v.y, v.z] for v in bb], np.float64)
        lo, hi = P.min(0), P.max(0)
    except Exception:
        t = mat.translation
        lo = hi = np.array([t.x, t.y, t.z], np.float64)
    nv = len(ob.data.vertices) if ob.type == "MESH" else 0
    return dict(center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), verts=int(nv), instances=0, evaluated=False)


def rule_export(ob, scene, vl):
    """開いたときのシーン・ビューレイヤーで「見えていてレンダーにも写る」かを、.blend の状態だけから独立に判定する"""
    if ob.type in ("LIGHT", "CAMERA"):
        return False, "light/camera"
    if ob.name not in scene.objects:
        return False, "not in active scene"
    if ob.name not in vl.objects:
        return False, "collection excluded in view layer"
    if not ob.visible_get(view_layer=vl):
        return False, "hidden in viewport"
    if ob.hide_render:
        return False, "hide_render"
    # コレクションのレンダー無効 (親をたどる)
    parents = {}

    def walk(c):
        for ch in c.children:
            parents.setdefault(ch.name, []).append(c)
            walk(ch)

    walk(scene.collection)

    def coll_renders(c):
        if c.hide_render:
            return False
        if c == scene.collection:
            return True
        return any(coll_renders(p) for p in parents.get(c.name, []))

    if not any(coll_renders(c) for c in ob.users_collection if c == scene.collection or c.name in parents):
        return False, "collection render disabled"
    if not ob.visible_camera:
        return False, "camera ray visibility off"
    if ob.is_holdout:
        return False, "holdout"
    if ob.type == "EMPTY":
        if ob.instance_type == "COLLECTION" and ob.instance_collection is not None and len(ob.instance_collection.all_objects):
            return True, "collection instance"
        return False, "empty without geometry"
    for ps in ob.particle_systems:
        if ps.settings.render_type != "NONE" and not ob.show_instancer_for_render:
            return False, "particle emitter not rendered"
    return True, "visible"


def finalize_manifest():
    bpy.ops.wm.open_mainfile(filepath=BLEND)
    scene = bpy.context.scene
    vl = bpy.context.view_layer
    assert scene.name == ACTIVE_SCENE, "開いたシーンが想定と違う: %s" % scene.name
    assert vl.name == VL_SHOW, "開いたビューレイヤーが想定と違う: %s" % vl.name
    meas = measure()
    # 評価できなかった (ビューレイヤー外・非表示) オブジェクトは、一時的に全部表示にして測り直す (保存はしない)
    missing = [o.name for o in bpy.data.objects if o.name not in meas and o.type in GEOM_TYPES]
    mismatches = []
    for ob in bpy.data.objects:
        ok, why = rule_export(ob, scene, vl)
        if ob.name in REG and REG[ob.name]["should_export"] != ok:
            mismatches.append((ob.name, REG[ob.name]["should_export"], ok, why))
    if mismatches:
        print("RULE MISMATCH:", mismatches)
        raise SystemExit("should_export の宣言と独立判定が食い違う: %r" % (mismatches,))
    def unhide_all():
        def ex(lc):
            lc.exclude = False
            lc.hide_viewport = False
            for c in lc.children:
                ex(c)
        ex(vl.layer_collection)
        for ob in bpy.data.objects:
            if ob.name in scene.objects:
                ob.hide_viewport = False
                try:
                    ob.hide_set(False, view_layer=vl)
                except Exception:
                    pass
        for c in bpy.data.collections:
            c.hide_viewport = False
        bpy.context.view_layer.update()

    if missing:
        unhide_all()
        meas2 = measure()
        for nm in missing:
            if nm in meas2:
                meas[nm] = meas2[nm]
    # 別シーンだけにあるもの: ウィンドウのシーンを切り替えて測る
    alt = bpy.data.scenes[ALT_SCENE]
    still = [o.name for o in bpy.data.objects if o.name not in meas]
    alt_only = [n for n in still if n in alt.objects]
    if alt_only:
        win = bpy.context.window_manager.windows[0]
        win.scene = alt
        meas3 = measure()
        for nm in alt_only:
            if nm in meas3:
                meas[nm] = meas3[nm]
        win.scene = scene
    rows = []
    for ob in sorted(bpy.data.objects, key=lambda o: o.name):
        r = REG[ob.name]
        if ob.name in meas:
            m = meas[ob.name]
        else:
            m = raw_measure(ob)
        inst_n = r["instances"]
        rows.append(dict(
            name=ob.name, type=ob.type, technique=r["technique"], should_export=r["should_export"], why=r["why"],
            appearance=r["appearance"],
            world_bbox_center=[round(v, 4) for v in m["center"]],
            world_bbox_size=[round(v, 4) for v in m["size"]],
            approx_vertex_count=int(m["verts"]), instances=inst_n,
            evaluated_in_depsgraph=bool(m["evaluated"]),
            **r["extra"]))
    return rows


def main():
    I, M = build()
    # 保存 (1 回目: 絶対パスのまま) -> パスを相対化 -> 保存 (2 回目)
    # packed 専用画像: 元ファイルのパスを消して、.blend に埋め込んだ版だけが残る形にする
    img = bpy.data.images["emblem_packed.png"]
    img.filepath = "//textures/emblem_packed.png"       # 実在しないパス (packed のみ)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=False)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=False)
    if os.path.exists(BLEND + "1"):
        os.remove(BLEND + "1")       # 上書き保存でできるバックアップは要らない
    rows = finalize_manifest()
    notes = list(NOTES) + [
        "座標は Z 上。舞台は +Y 側 (プロセニアム壁 y=0)、客席は -Y 側。1 BU = 1 m。",
        "world_bbox_center / size は、保存した .blend を同じ版で開き直し、現在フレーム(%d)の評価済み depsgraph から頂点をワールド座標にして測った値 (AABB)。"
        "GN・コレクションインスタンスは、そのオブジェクトが生む全インスタンスの和集合。パーティクルの粒は含めない。" % FRAME_NOW,
        "ビューレイヤー外・非表示・別シーンにしかないオブジェクトは、測るために一時的に表示して評価している (evaluated_in_depsgraph=true)。"
        "どのシーンにも置かれていないオブジェクトだけは評価できないので、生の bound_box (evaluated_in_depsgraph=false)。",
        "appearance の rgb / dominant_rgb は sRGB の表示値 (0..1)。procedural は Principled の Base Color に繋いだ ColorRamp の 2 色の平均を代表色にした。",
        "instances の数え方: 見た目に複製されている葉の数。GN は生成インスタンス数、配列は count (複数あれば積)、Mirror は 2、コレクションインスタンスの Empty は元コレクション内の配列の個数 (12)。"
        "座席は合計 %d 席 (GN 前方 %d + 後方コレクション %d + バルコニー GN %d)。" % (
            18 * 28 + 12 * 12 + 156, 18 * 28, 12 * 12, 156),
        "approx_vertex_count は評価済みメッシュ (ビューポート側のモディファイア設定) の頂点数。インスタンスはその分だけ加算。CURVES は制御点数。",
        "曖昧: Guide_Marker_Box (display_type=WIRE だが render は有効) は true にした。表示タイプはビューポートだけの設定で、レンダーには普通の箱として写るため。",
        "曖昧: Holdout_Patch (is_holdout) は false にした。ビューポートには見えるが、レンダーでは背景を抜く穴になり『写る』とは言えないため。",
        "曖昧: Confetti_Emitter は「エミッタを描画」オフなので should_export=false (発生元のメッシュ自体は写らない)。"
        "ただし紙吹雪の粒はオブジェクトインスタンスとして写る。粒を出力に含めるかは変換ツール側の方針次第 (この manifest では粒を別行にしていない)。",
        "Seat_Proto / Confetti_Piece / Frame_Profile は目アイコンで隠した『元』オブジェクト。SeatRow_Mesh は除外コレクション内。いずれも元は false、"
        "それを使う Seats_Orchestra / Seats_Balcony / Row_*_* / Confetti_Emitter 側は並べた結果として扱う。",
        "開いたときのシーンは %s (bpy.data.scenes の先頭ではない: 先頭は %s)。ビューレイヤーは %s (view_layers の 2 番目: 先頭は %s)。"
        % (ACTIVE_SCENE, ALT_SCENE, VL_SHOW, VL_REHEARSAL),
        "Col_Architecture は両方のシーンに繋がっている。Layout_B にしかないのは Alt_* と Cam_Alt / Alt_Sun。",
        "emblem_packed.png は .blend に pack されただけで、filepath は存在しない //textures/emblem_packed.png を指す。控えは reference_images/emblem_packed.png。",
        "Chandelier_Beads / Rope_Barrier のマテリアルは GN の Set Material で付く。オブジェクトのマテリアルスロットは空。",
        "Curtain_Border_2 はメッシュを Border_1 と共有しているが、マテリアルスロットが OBJECT リンクで紺色に差し替わっている。見た目は紺色の無地。",
        "座席の元 Seat_Proto は 2 マテリアル (布 = seat_fabric.png が大半、金属フレーム)。appearance は大半を占める布側を書いた。",
        "4.2 と 5.2 で測定値が変わるのは 2 件だけ (他は 1e-4 以内で一致): Chandelier_Beads は GN の Random Value の値が版でわずかに違い bbox が最大 1 cm ずれる (おそらく乱数列の差)。"
        "Tassels_Gold は CURVES の bound_box が 5.x では radius を含み 4.2 では含まない (y 方向の厚みが 0.036 対 0)。Cloth の結果は両版で一致した。",
        "Blender %s で生成。4.2 と 5.2 の差: 5.x は GN の Transform/Resample のモード設定がソケット化、Random Value のソケット構成が違う (どちらも名前で解決)。"
        "マテリアルのブレンド設定は両方の属性を hasattr で分岐して設定。" % VER_STR,
    ]
    manifest = dict(
        stage="theater", title="プロセニアム付き劇場 (緞帳・袖幕・約 %d 席・2階バルコニー・ピット・シャンデリア)" % (18 * 28 + 12 * 12 + 156),
        blender_version=VER_STR, active_scene=ACTIVE_SCENE, active_view_layer=VL_SHOW,
        other_scenes=[ALT_SCENE], other_view_layers=[VL_REHEARSAL],
        frame_current=FRAME_NOW,
        objects=rows, notes=notes)
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    tot_v = sum(r["approx_vertex_count"] for r in rows if r["should_export"])
    print("MANIFEST OK: objects=%d export=%d verts(export)=%d" % (len(rows), sum(1 for r in rows if r["should_export"]), tot_v))
    print("STATS materials=%d images=%d node_groups=%d scenes=%d view_layers(active scene)=%d" % (
        len(bpy.data.materials), len(bpy.data.images), len(bpy.data.node_groups), len(bpy.data.scenes), len(bpy.context.scene.view_layers)))
    print("GENERATION SECONDS: %.1f" % (time.time() - T0))


main()
