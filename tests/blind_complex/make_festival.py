# -*- coding: utf-8 -*-
"""
make_festival.py  --  blind-test stage generator: a large multi-stage outdoor festival venue.

  <Blender> -b --factory-startup -P make_festival.py -- <output folder>

Creates in <output folder>:
  festival.blend      the stage (opens on scene "Festival", view layer "Final", frame 37)
  lib_props.blend     library file that festival.blend links from (+ one library override)
  textures/           every image used (generated here, nothing downloaded)
  manifest.json       what an ideal converter should (not) export, measured on the *evaluated*
                      scene (modifiers / constraints / drivers / animation / cloth cache applied)

Works on Blender 4.2 LTS and 5.x (differences are branched with hasattr / version checks and
are listed in manifest["notes"]).
"""
import bpy, bmesh, math, os, sys, json, random, time, zlib, struct, shutil
import numpy as np
from mathutils import Vector, Matrix, Euler, Quaternion

T0 = time.time()
BV = tuple(bpy.app.version)
V5 = BV[0] >= 5
_argv = sys.argv
_args = _argv[_argv.index('--') + 1:] if '--' in _argv else []
OUT = os.path.abspath(_args[0] if _args else os.path.join(os.getcwd(), 'festival_out'))
TEXDIR = os.path.join(OUT, 'textures')
FRAME_OPEN = 37            # frame the file is saved at (= "the frame it opens on")
FRAME_END = 240
NOTES = []                 # filled while building; written to manifest["notes"]
STOP_AFTER = os.environ.get('FEST_STOP', '')   # development switch only

random.seed(20261016)
RNG = random.Random(20261016)


def log(*a):
    print('[festival %6.1fs]' % (time.time() - T0), *a, flush=True)


# ---------------------------------------------------------------- colours
def s2l(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def l2s(c):
    return c * 12.92 if c <= 0.0031308 else 1.055 * (c ** (1 / 2.4)) - 0.055


def lin3(rgb):
    return (s2l(rgb[0]), s2l(rgb[1]), s2l(rgb[2]))


PAL = dict(
    red=(0.86, 0.16, 0.18), orange=(0.96, 0.55, 0.12), yellow=(0.98, 0.84, 0.18), green=(0.20, 0.62, 0.28),
    teal=(0.10, 0.58, 0.62), blue=(0.15, 0.36, 0.82), navy=(0.08, 0.12, 0.38), purple=(0.52, 0.22, 0.70),
    pink=(0.95, 0.45, 0.70), white=(0.94, 0.94, 0.92), cream=(0.93, 0.88, 0.72), gray=(0.50, 0.50, 0.52),
    dgray=(0.20, 0.20, 0.22), black=(0.05, 0.05, 0.06), brown=(0.45, 0.28, 0.15), tan=(0.76, 0.62, 0.42),
    lime=(0.62, 0.85, 0.20), cyan=(0.20, 0.80, 0.90), magenta=(0.90, 0.15, 0.60), sand=(0.85, 0.76, 0.55),
    steel=(0.60, 0.62, 0.66), skin1=(0.96, 0.78, 0.66), skin2=(0.80, 0.58, 0.44), skin3=(0.55, 0.37, 0.27),
)
PAL_KEYS = ['red', 'orange', 'yellow', 'green', 'teal', 'blue', 'purple', 'pink', 'lime', 'cyan', 'magenta', 'sand']


def C(name):
    return PAL[name]


def mixrgb(a, b, t):
    return tuple(a[i] * (1 - t) + b[i] * t for i in range(3))


def shade(c, f):
    return tuple(max(0.0, min(1.0, x * f)) for x in c)


# ---------------------------------------------------------------- textures (generated, never downloaded)
def _xy(n):
    a = (np.arange(n, dtype=np.float32) + 0.5) / n
    return a[None, :], a[:, None]


def _col(c):
    return np.asarray(c, np.float32)


def mixc(c1, c2, m):
    m = m[..., None].astype(np.float32)
    return _col(c1) * (1 - m) + _col(c2) * m


def vnoise(n, cells, seed):
    rng = np.random.default_rng(seed)
    g = rng.random((cells + 1, cells + 1), dtype=np.float32)
    g[-1, :] = g[0, :]
    g[:, -1] = g[:, 0]
    a = np.arange(n, dtype=np.float32) / n * cells
    i0 = np.floor(a).astype(np.int32)
    f = a - i0
    f = f * f * (3 - 2 * f)
    i1 = np.minimum(i0 + 1, cells)
    gx = g[:, i0] * (1 - f)[None, :] + g[:, i1] * f[None, :]
    return gx[i0, :] * (1 - f)[:, None] + gx[i1, :] * f[:, None]


def fbm(n, cells, octs, seed):
    out = np.zeros((n, n), np.float32)
    tot = 0.0
    for k in range(octs):
        w = 0.5 ** k
        out += w * vnoise(n, min(cells * (2 ** k), n // 2), seed * 31 + k)
        tot += w
    return out / tot


def p_checker(n, c1, c2, cells, **k):
    X, Y = _xy(n)
    m = (np.floor(X * cells) + np.floor(Y * cells)) % 2
    return mixc(c1, c2, m)


def p_stripes(n, c1, c2, count, angle=0.0, **k):
    X, Y = _xy(n)
    u = X * math.cos(angle) + Y * math.sin(angle)
    return mixc(c1, c2, np.floor(u * count) % 2)


def p_bricks(n, c1, c2, rows, cols, seed=1, mortar=0.07, **k):
    X, Y = _xy(n)
    row = np.floor(Y * rows)
    xo = X * cols + (row % 2) * 0.5
    bi = np.floor(xo)
    bx = xo - bi
    by = Y * rows - row
    tint = (np.sin((bi + row * 17.0 + seed) * 12.9898) * 43758.5453) % 1.0
    base = mixc(c1, c2, tint.astype(np.float32))
    nz = 0.88 + 0.12 * fbm(n, 24, 3, seed)
    base = base * nz[..., None]
    mort = ((bx < mortar * 1.6) | (by < mortar)).astype(np.float32)
    return mixc(0, 0, mort) * 0 + base * (1 - mort[..., None]) + _col((0.78, 0.76, 0.72)) * mort[..., None]


def p_planks(n, c1, c2, planks, seed=1, ring=False, **k):
    X, Y = _xy(n)
    pid = np.floor(X * planks)
    tint = ((np.sin((pid + seed) * 78.233) * 43758.5453) % 1.0).astype(np.float32)
    nz = fbm(n, 6, 3, seed)
    grain = 0.5 + 0.5 * np.sin((Y * 14.0 + nz * 5.0 + tint * 9.0) * 2 * math.pi)
    base = mixc(c1, c2, np.clip(tint * 0.7 + grain * 0.3, 0, 1))
    gap = ((X * planks - pid) < 0.03).astype(np.float32)
    base = base * (1 - 0.65 * gap[..., None])
    if ring:
        r = np.sqrt((X - 0.5) ** 2 + (Y - 0.5) ** 2)
        for rr, wd, cc in ((0.32, 0.012, C('white')), (0.26, 0.006, C('yellow')), (0.12, 0.02, C('red'))):
            m = (np.abs(r - rr) < wd).astype(np.float32)
            base = base * (1 - m[..., None]) + _col(cc) * m[..., None]
        bar = ((np.abs(X - 0.5) < 0.004) | (np.abs(Y - 0.5) < 0.004)).astype(np.float32)
        base = base * (1 - bar[..., None]) + _col(C('white')) * bar[..., None]
    return base


def p_noise(n, c1, c2, cells, octs=4, seed=1, **k):
    return mixc(c1, c2, np.clip(fbm(n, cells, octs, seed), 0, 1))


def p_dots(n, c1, c2, cells, rad=0.32, **k):
    X, Y = _xy(n)
    fx = (X * cells) % 1 - 0.5
    fy = (Y * cells) % 1 - 0.5
    return mixc(c1, c2, (np.sqrt(fx * fx + fy * fy) < rad).astype(np.float32))


def p_rings(n, c1, c2, count, **k):
    X, Y = _xy(n)
    r = np.sqrt((X - 0.5) ** 2 + (Y - 0.5) ** 2)
    return mixc(c1, c2, np.floor(r * count * 2) % 2)


def p_gridlines(n, c1, c2, cells, w=0.06, **k):
    X, Y = _xy(n)
    fx = (X * cells) % 1
    fy = (Y * cells) % 1
    return mixc(c1, c2, ((fx < w) | (fy < w)).astype(np.float32))


def p_gradient(n, c1, c2, angle=0.0, **k):
    X, Y = _xy(n)
    return mixc(c1, c2, np.clip(X * math.cos(angle) + Y * math.sin(angle), 0, 1))


def p_led(n, seed=1, **k):
    X, Y = _xy(n)
    rng = np.random.default_rng(seed)
    t = (X * 0.6 + Y * 0.4 + 0.15 * np.sin(Y * 11 + seed)).astype(np.float32)
    ph = np.array([0.0, 0.33, 0.67], np.float32)
    col = 0.5 + 0.5 * np.cos(2 * math.pi * (t[..., None] * 1.3 + ph[None, None, :] + seed * 0.11))
    for i in range(7):
        cx, cy, r = rng.random(), rng.random(), 0.05 + 0.18 * rng.random()
        d = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        m = np.clip((r - d) / (0.01), 0, 1)
        cc = _col(rng.random(3) * 0.6 + 0.4)
        col = col * (1 - m[..., None]) + cc * m[..., None]
    px = max(n // 256, 2)
    gx = (np.arange(n) % px < px - 1).astype(np.float32)
    mask = gx[None, :] * gx[:, None]
    return col * (0.55 + 0.45 * mask[..., None])


def p_zigzag(n, c1, c2, count, **k):
    X, Y = _xy(n)
    tri = np.abs(((X * count) % 1) * 2 - 1)
    return mixc(c1, c2, (Y * count % 1 < tri).astype(np.float32))


def p_flag(n, c1, c2, c3=(1, 1, 1), kind='tricolor_h', **k):
    X, Y = _xy(n)
    if kind == 'tricolor_h':
        i = np.minimum((Y * 3).astype(np.int32), 2)
        base = np.choose(i[..., None] * np.ones(3, np.int32), [_col(c1) + 0 * Y[..., None], _col(c2) + 0 * Y[..., None], _col(c3) + 0 * Y[..., None]])
    elif kind == 'tricolor_v':
        i = np.minimum((X * 3).astype(np.int32), 2) + 0 * Y.astype(np.int32)
        base = np.choose(i[..., None] * np.ones(3, np.int32), [_col(c1) + 0 * Y[..., None], _col(c2) + 0 * Y[..., None], _col(c3) + 0 * Y[..., None]])
    elif kind == 'cross':
        m = ((np.abs(X - 0.38) < 0.09) | (np.abs(Y - 0.5) < 0.12)).astype(np.float32)
        base = mixc(c1, c2, m)
    elif kind == 'disc':
        r = np.sqrt(((X - 0.5) * 1.5) ** 2 + (Y - 0.5) ** 2)
        base = mixc(c1, c2, (r < 0.28).astype(np.float32))
    elif kind == 'diag':
        base = mixc(c1, c2, (X * 1.6 > Y * 1.0 + 0.3 * 0 + (0.5 - 0.5 * 1.6) * 0 + 0).astype(np.float32))
        base = mixc(c1, c2, ((X - Y) > 0).astype(np.float32))
    elif kind == 'quad':
        base = mixc(c1, c2, ((X > 0.5) ^ (Y > 0.5)).astype(np.float32) + 0 * X)
    else:
        base = mixc(c1, c2, np.floor(Y * 7) % 2 + 0 * X)
    return base


def p_sign(n, c1, c2, seed=1, **k):
    X, Y = _xy(n)
    rng = np.random.default_rng(seed)
    base = np.ones((n, n, 3), np.float32) * _col(c1)
    rows = 3
    for r in range(rows):
        y0 = 0.14 + r * 0.27
        x = 0.08
        while x < 0.86:
            w = 0.04 + 0.06 * rng.random()
            m = ((X > x) & (X < x + w) & (Y > y0) & (Y < y0 + 0.17 * (0.6 if r else 1.0))).astype(np.float32)
            base = base * (1 - m[..., None]) + _col(c2) * m[..., None]
            x += w + 0.025
    edge = ((X < 0.03) | (X > 0.97) | (Y < 0.03) | (Y > 0.97)).astype(np.float32)
    return base * (1 - edge[..., None]) + _col(c2) * edge[..., None]


def p_grass(n, seed=1, path=False, **k):
    X, Y = _xy(n)
    f1 = fbm(n, 8, 5, seed)
    f2 = fbm(n, 64, 2, seed + 5)
    base = mixc((0.13, 0.30, 0.09), (0.36, 0.55, 0.16), np.clip(f1 * 0.8 + f2 * 0.4, 0, 1))
    if path:
        dist = np.abs(Y - 0.5 - 0.06 * np.sin(X * 14))
        m = np.clip((0.035 - dist) / 0.012, 0, 1) * (0.7 + 0.3 * f2)
        base = base * (1 - m[..., None]) + _col((0.55, 0.45, 0.30)) * m[..., None]
        dist2 = np.abs(X - 0.5 - 0.04 * np.cos(Y * 9))
        m2 = np.clip((0.03 - dist2) / 0.012, 0, 1) * (0.7 + 0.3 * f2)
        base = base * (1 - m2[..., None]) + _col((0.55, 0.45, 0.30)) * m2[..., None]
    return base


def p_tiles(n, c1, c2, cells, seed=1, **k):
    X, Y = _xy(n)
    ix = np.floor(X * cells)
    iy = np.floor(Y * cells)
    tint = ((np.sin((ix * 12.9 + iy * 78.2 + seed) * 4.1) * 43758.5453) % 1.0).astype(np.float32)
    base = mixc(c1, c2, tint)
    grout = (((X * cells) % 1 < 0.04) | ((Y * cells) % 1 < 0.04)).astype(np.float32)
    return base * (1 - 0.6 * grout[..., None])


def p_metal(n, c1, c2, seed=1, **k):
    X, Y = _xy(n)
    f = fbm(n, 4, 3, seed)
    streak = 0.5 + 0.5 * np.sin(Y * n * 0.35 + f * 20)
    base = mixc(c1, c2, np.clip(f * 0.6 + streak * 0.4, 0, 1))
    rng = np.random.default_rng(seed)
    sc = (rng.random((n, n), dtype=np.float32) > 0.9993).astype(np.float32)
    return np.clip(base + sc[..., None] * 0.4, 0, 1)


def p_asphalt(n, seed=1, **k):
    rng = np.random.default_rng(seed)
    f = fbm(n, 16, 4, seed)
    sp = rng.random((n, n), dtype=np.float32)
    v = 0.16 + 0.10 * f + 0.16 * (sp > 0.93)
    return np.repeat(v[..., None], 3, axis=2) * np.array([1.0, 1.0, 1.05], np.float32)


def p_concrete(n, seed=1, **k):
    rng = np.random.default_rng(seed)
    f = fbm(n, 8, 5, seed)
    sp = rng.random((n, n), dtype=np.float32)
    v = 0.52 + 0.16 * f + 0.06 * (sp > 0.96)
    X, Y = _xy(n)
    joint = (((X * 4) % 1 < 0.006) | ((Y * 4) % 1 < 0.006)).astype(np.float32)
    v = v * (1 - 0.35 * joint)
    return np.repeat(v[..., None], 3, axis=2) * np.array([1.0, 0.99, 0.95], np.float32)


def p_cloth(n, c1, c2, kind='plaid', seed=1, **k):
    X, Y = _xy(n)
    if kind == 'plaid':
        a = (np.floor(X * 8) % 2).astype(np.float32)
        b = (np.floor(Y * 8) % 2).astype(np.float32)
        return mixc(c1, c2, np.clip(a * 0.5 + b * 0.5, 0, 1))
    if kind == 'polka':
        return p_dots(n, c1, c2, 6, 0.28)
    if kind == 'stripes':
        return p_stripes(n, c1, c2, 10, 0.3)
    if kind == 'camo':
        f = fbm(n, 5, 3, seed)
        return mixc(c1, c2, (f > 0.5).astype(np.float32))
    return mixc(c1, c2, np.floor(Y * 4) % 2 + 0 * X)


def a_chainlink(n, c, cells, **k):
    X, Y = _xy(n)
    d1 = np.abs(((X + Y) * cells) % 1 - 0.5)
    d2 = np.abs(((X - Y) * cells) % 1 - 0.5)
    line = ((d1 > 0.42) | (d2 > 0.42)).astype(np.float32)
    rgba = np.ones((n, n, 4), np.float32)
    rgba[..., :3] = _col(c)
    rgba[..., 3] = line
    return rgba


def a_leaf(n, seed=1, **k):
    X, Y = _xy(n)
    f = fbm(n, 6, 4, seed)
    r = np.sqrt((X - 0.5) ** 2 + (Y - 0.5) ** 2)
    alpha = ((r + (f - 0.5) * 0.35) < 0.36).astype(np.float32)
    rgba = np.ones((n, n, 4), np.float32)
    rgba[..., :3] = mixc((0.08, 0.30, 0.08), (0.30, 0.60, 0.14), np.clip(fbm(n, 12, 3, seed + 3), 0, 1))
    rgba[..., 3] = alpha
    return rgba


def a_banner(n, c1, c2, seed=1, **k):
    X, Y = _xy(n)
    inside = (np.abs(X - 0.5) < 0.485) & (Y > 0.08 + 0.05 * np.sin(X * 18)) & (Y < 0.92)
    stripes = np.floor((X * 24) + 0) % 2
    base = mixc(c1, c2, stripes.astype(np.float32))
    r = np.sqrt(((X - 0.5) * 2.2) ** 2 + (Y - 0.5) ** 2)
    base = base * (1 - (r < 0.3)[..., None]) + _col(C('yellow')) * (r < 0.3)[..., None]
    for i in range(6):
        m = ((X > 0.12 + i * 0.13) & (X < 0.2 + i * 0.13) & (Y > 0.78) & (Y < 0.88)).astype(np.float32)
        base = base * (1 - m[..., None]) + _col(C('white')) * m[..., None]
    rgba = np.ones((n, n, 4), np.float32)
    rgba[..., :3] = base
    rgba[..., 3] = inside.astype(np.float32)
    return rgba


def a_neon(n, c, **k):
    X, Y = _xy(n)
    d = np.maximum(np.abs(X - 0.5) - 0.38, np.abs(Y - 0.5) - 0.28)
    line = np.exp(-((d / 0.018) ** 2))
    rgba = np.ones((n, n, 4), np.float32)
    rgba[..., :3] = _col(c)
    rgba[..., 3] = np.clip(line * 1.2, 0, 1)
    return rgba


def a_grassblade(n, seed=1, **k):
    X, Y = _xy(n)
    rng = np.random.default_rng(seed)
    alpha = np.zeros((n, n), np.float32)
    for i in range(14):
        x0 = rng.random() * 0.9 + 0.05
        lean = (rng.random() - 0.5) * 0.3
        h = 0.55 + 0.4 * rng.random()
        yy = 1 - Y
        cx = x0 + lean * yy * yy
        w = 0.035 * np.clip(1 - yy / h, 0, 1)
        alpha = np.maximum(alpha, ((np.abs(X - cx) < w) & (yy < h)).astype(np.float32))
    rgba = np.ones((n, n, 4), np.float32)
    rgba[..., :3] = mixc((0.10, 0.34, 0.08), (0.45, 0.70, 0.18), np.clip(1 - Y, 0, 1))
    rgba[..., 3] = alpha
    return rgba


def write_png(path, arr):
    h, w, c = arr.shape
    raw = np.concatenate([np.zeros((h, 1), np.uint8), arr.reshape(h, w * c)], axis=1).tobytes()

    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6 if c == 4 else 2, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(raw, 3)) + chunk(b'IEND', b''))


def write_tga(path, arr):
    h, w, c = arr.shape
    bgr = arr[..., [2, 1, 0]] if c == 3 else arr[..., [2, 1, 0, 3]]
    hdr = struct.pack('<BBBHHBHHHHBB', 0, 0, 2, 0, 0, 0, 0, 0, w, h, 8 * c, 0x20 | (8 if c == 4 else 0))
    with open(path, 'wb') as f:
        f.write(hdr + np.ascontiguousarray(bgr).tobytes())


def write_bmp(path, arr):
    h, w, c = arr.shape
    rgb = arr[..., :3][..., ::-1][::-1]
    rowb = (w * 3 + 3) & ~3
    pad = rowb - w * 3
    data = b''.join(rgb[y].tobytes() + b'\0' * pad for y in range(h))
    hdr = b'BM' + struct.pack('<IHHI', 54 + len(data), 0, 0, 54) + struct.pack('<IiiHHIIiiII', 40, w, h, 1, 24, 0, len(data), 2835, 2835, 0, 0)
    with open(path, 'wb') as f:
        f.write(hdr + data)


def write_jpg(path, arr):
    n_h, n_w = arr.shape[:2]
    img = bpy.data.images.new('__tmp_jpg', n_w, n_h, alpha=False)
    flat = np.ones((n_h, n_w, 4), np.float32)
    flat[..., :3] = arr[..., :3].astype(np.float32) / 255.0
    img.pixels.foreach_set(flat[::-1].ravel())
    img.filepath_raw = path
    img.file_format = 'JPEG'
    img.save()
    bpy.data.images.remove(img)


IMG_FILE = {}        # key -> file name (with extension) inside textures/
IMG_SIZE = {}


def _texture_table():
    T = []

    def A(key, n, fn, fmt='png', **kw):
        T.append((key, n, fn, fmt, kw))
    A('stage_floor_4k', 4096, p_planks, c1=C('brown'), c2=C('tan'), planks=32, seed=11, ring=True)
    A('led_wall_4k', 4096, p_led, seed=3)
    A('ground_4k', 4096, p_grass, seed=5, path=True)
    A('banner_main_4k', 4096, a_banner, c1=C('magenta'), c2=C('navy'), seed=2)
    A('truss_steel_2k', 2048, p_metal, c1=(0.62, 0.64, 0.68), c2=(0.30, 0.31, 0.34), seed=21)
    A('tent_canvas_2k', 2048, p_stripes, c1=C('cream'), c2=C('red'), count=16)
    A('brick_wall_2k', 2048, p_bricks, c1=(0.62, 0.28, 0.20), c2=(0.45, 0.20, 0.15), rows=24, cols=12, seed=4)
    A('asphalt_2k', 2048, p_asphalt, seed=8)
    A('concrete_2k', 2048, p_concrete, seed=9)
    A('pavement_2k', 2048, p_tiles, c1=(0.72, 0.70, 0.66), c2=(0.55, 0.52, 0.50), cells=16)
    fac = [('facade_01', p_tiles, dict(c1=C('cream'), c2=C('sand'), cells=10), 'png'),
           ('facade_02', p_bricks, dict(c1=(0.80, 0.70, 0.55), c2=(0.65, 0.50, 0.38), rows=16, cols=8, seed=2), 'jpg'),
           ('facade_03', p_stripes, dict(c1=C('teal'), c2=shade(C('teal'), 0.7), count=12, angle=math.pi / 2), 'png'),
           ('facade_04', p_tiles, dict(c1=C('white'), c2=C('steel'), cells=8, seed=4), 'png'),
           ('facade_05', p_checker, dict(c1=C('navy'), c2=C('blue'), cells=14), 'jpg'),
           ('facade_06', p_zigzag, dict(c1=C('orange'), c2=C('cream'), count=10), 'png')]
    for k, fn, kw, fm in fac:
        A(k + '_1k', 1024, fn, fm, **kw)
    A('roof_tiles_01_1k', 1024, p_bricks, c1=(0.55, 0.15, 0.12), c2=(0.40, 0.10, 0.10), rows=20, cols=14, seed=7, mortar=0.03)
    A('roof_tiles_02_1k', 1024, p_bricks, c1=(0.20, 0.25, 0.30), c2=(0.12, 0.15, 0.20), rows=20, cols=14, seed=8, mortar=0.03)
    A('counter_wood_01_1k', 1024, p_planks, c1=C('brown'), c2=C('tan'), planks=6, seed=3)
    A('counter_wood_02_1k', 1024, p_planks, 'jpg', c1=shade(C('brown'), 0.7), c2=C('brown'), planks=9, seed=4)
    A('counter_wood_03_1k', 1024, p_planks, c1=C('sand'), c2=C('tan'), planks=5, seed=5)
    A('barrier_metal_1k', 1024, p_metal, c1=(0.72, 0.72, 0.74), c2=(0.42, 0.42, 0.45), seed=31)
    A('speaker_cab_1k', 1024, p_noise, 'jpg', c1=(0.05, 0.05, 0.06), c2=(0.16, 0.16, 0.18), cells=64, octs=2, seed=32)
    A('led_sub_a_1k', 1024, p_led, seed=7)
    A('led_sub_b_1k', 1024, p_led, seed=9)
    A('mirror_tiles_1k', 1024, p_checker, c1=(0.92, 0.94, 0.98), c2=(0.55, 0.58, 0.65), cells=48)
    A('chainlink_1k', 1024, a_chainlink, c=(0.62, 0.64, 0.66), cells=20)
    A('statue_marble_1k', 1024, p_noise, 'jpg', c1=(0.90, 0.90, 0.92), c2=(0.55, 0.57, 0.62), cells=5, octs=5, seed=33)
    aw = [(PAL_KEYS[i % 12], PAL_KEYS[(i * 5 + 3) % 12]) for i in range(12)]
    for i, (a, b) in enumerate(aw):
        if i % 3 == 0:
            A('awning_%02d_512' % (i + 1), 512, p_stripes, c1=C(a), c2=C('white'), count=10 + i, angle=0.0)
        elif i % 3 == 1:
            A('awning_%02d_512' % (i + 1), 512, p_stripes, c1=C(a), c2=C(b), count=8 + i, angle=math.pi / 2)
        else:
            A('awning_%02d_512' % (i + 1), 512, p_checker, c1=C(a), c2=C('cream'), cells=6 + i)
    fl = [('tricolor_h', 'red', 'white', 'blue'), ('tricolor_v', 'green', 'white', 'red'), ('cross', 'blue', 'yellow', None),
          ('disc', 'white', 'red', None), ('diag', 'black', 'yellow', None), ('quad', 'orange', 'navy', None),
          ('stripes', 'teal', 'white', None), ('tricolor_h', 'black', 'red', 'yellow'), ('cross', 'red', 'white', None),
          ('disc', 'navy', 'orange', None)]
    for i, (kind, a, b, c) in enumerate(fl):
        A('flag_%02d_512' % (i + 1), 512, p_flag, kind=kind, c1=C(a), c2=C(b), c3=C(c or b))
    for i in range(10):
        A('sign_%02d_512' % (i + 1), 512, p_sign, c1=C(PAL_KEYS[(i * 7) % 12]), c2=C('white') if i % 2 else C('black'), seed=40 + i)
    A('leaf_alpha_512', 512, a_leaf, seed=6)
    A('grass_card_512', 512, a_grassblade, seed=12)
    A('neon_alpha_512', 512, a_neon, c=C('cyan'))
    kinds = ['plaid', 'polka', 'stripes', 'camo', 'plaid', 'polka']
    for i in range(6):
        A('cloth_%02d_256' % (i + 1), 256, p_cloth, 'bmp' if i == 5 else 'png', c1=C(PAL_KEYS[(i * 2) % 12]), c2=C(PAL_KEYS[(i * 2 + 5) % 12]), kind=kinds[i], seed=50 + i)
    for i in range(8):
        fm = 'tga' if i >= 6 else 'png'
        A('prop_%02d_256' % (i + 1), 256, p_zigzag if i % 2 else p_dots, fm, c1=C(PAL_KEYS[(i * 3) % 12]), c2=C('cream'), count=5, cells=5, rad=0.3)
    return T


def make_textures():
    os.makedirs(TEXDIR, exist_ok=True)
    cache = os.environ.get('FEST_TEXCACHE', '')
    table = _texture_table()
    t0 = time.time()
    for key, n, fn, fmt, kw in table:
        fname = '%s.%s' % (key, fmt)
        path = os.path.join(TEXDIR, fname)
        IMG_FILE[key] = fname
        IMG_SIZE[key] = n
        if cache and os.path.exists(os.path.join(cache, fname)):
            shutil.copyfile(os.path.join(cache, fname), path)
            continue
        arr = fn(n, **kw)
        if arr.shape[2] == 3:
            a8 = (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)
        else:
            a8 = (np.clip(arr, 0, 1) * 255 + 0.5).astype(np.uint8)
        if fmt == 'png':
            write_png(path, a8)
        elif fmt == 'tga':
            write_tga(path, a8)
        elif fmt == 'bmp':
            write_bmp(path, a8)
        elif fmt == 'jpg':
            write_jpg(path, a8)
        if cache:
            os.makedirs(cache, exist_ok=True)
            shutil.copyfile(path, os.path.join(cache, fname))
        del arr, a8
    log('textures: %d files (%d at 4096px) in %.1fs' % (len(table), sum(1 for t in table if t[1] == 4096), time.time() - t0))


# ---------------------------------------------------------------- materials
MAT = {}        # name -> bpy Material (only valid inside the current session/data)
MATAPP = {}     # material name -> appearance dict for the manifest (persists over file resets)
_IMGDATA = {}


def reset_data_caches():
    MAT.clear()
    _IMGDATA.clear()


def get_image(key):
    if key not in _IMGDATA:
        im = bpy.data.images.load(os.path.join(TEXDIR, IMG_FILE[key]), check_existing=True)
        _IMGDATA[key] = im
    return _IMGDATA[key]


def _new_mat(name):
    m = bpy.data.materials.new(name)
    if m.node_tree is None and hasattr(m, 'use_nodes'):
        m.use_nodes = True
    nt = m.node_tree
    return m, nt, nt.nodes.get('Principled BSDF'), nt.nodes.get('Material Output')


def _set(node, name, value):
    for s in node.inputs:
        if s.name == name:
            s.default_value = value
            return True
    return False


def _rgb4(rgb):
    return (*lin3(rgb), 1.0)


def mat_color(name, rgb, rough=0.6, metal=0.0):
    if name in MAT:
        return MAT[name]
    m, nt, bs, out = _new_mat(name)
    _set(bs, 'Base Color', _rgb4(rgb))
    _set(bs, 'Roughness', rough)
    _set(bs, 'Metallic', metal)
    m.diffuse_color = _rgb4(rgb)
    MAT[name] = m
    MATAPP[name] = {'type': 'color', 'rgb': [round(c, 4) for c in rgb], 'rgb_space': 'srgb'}
    return m


def mat_image(name, key, rough=0.7, metal=0.0, tile=None, emit=0.0):
    if name in MAT:
        return MAT[name]
    m, nt, bs, out = _new_mat(name)
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = get_image(key)
    if tile:
        tc = nt.nodes.new('ShaderNodeTexCoord')
        mp = nt.nodes.new('ShaderNodeMapping')
        mp.inputs['Scale'].default_value = (tile[0], tile[1], 1.0)
        nt.links.new(tc.outputs['UV'], mp.inputs['Vector'])
        nt.links.new(mp.outputs['Vector'], tex.inputs['Vector'])
    nt.links.new(tex.outputs['Color'], bs.inputs['Base Color'])
    _set(bs, 'Roughness', rough)
    _set(bs, 'Metallic', metal)
    if emit > 0:
        for nm in ('Emission Color', 'Emission'):
            if any(s.name == nm for s in bs.inputs):
                nt.links.new(tex.outputs['Color'], [s for s in bs.inputs if s.name == nm][0])
                break
        _set(bs, 'Emission Strength', emit)
    nt.nodes.active = tex
    m.diffuse_color = (0.6, 0.6, 0.6, 1.0)
    MAT[name] = m
    MATAPP[name] = {'type': 'image', 'image': IMG_FILE[key]}
    return m


def _alpha_mode(m, blend):
    if hasattr(m, 'surface_render_method'):
        m.surface_render_method = 'BLENDED' if blend else 'DITHERED'
    if hasattr(m, 'blend_method'):
        try:
            m.blend_method = 'BLEND' if blend else 'HASHED'
        except Exception:
            pass
    if hasattr(m, 'use_backface_culling'):
        m.use_backface_culling = False


def mat_alpha_image(name, key, rough=0.8):
    if name in MAT:
        return MAT[name]
    m, nt, bs, out = _new_mat(name)
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = get_image(key)
    nt.links.new(tex.outputs['Color'], bs.inputs['Base Color'])
    nt.links.new(tex.outputs['Alpha'], bs.inputs['Alpha'])
    _set(bs, 'Roughness', rough)
    nt.nodes.active = tex
    _alpha_mode(m, False)
    m.diffuse_color = (0.6, 0.6, 0.6, 1.0)
    MAT[name] = m
    MATAPP[name] = {'type': 'alpha_image', 'image': IMG_FILE[key]}
    return m


def mat_transparent(name, rgb, alpha=0.3, rough=0.05):
    if name in MAT:
        return MAT[name]
    m, nt, bs, out = _new_mat(name)
    _set(bs, 'Base Color', _rgb4(rgb))
    _set(bs, 'Alpha', alpha)
    _set(bs, 'Roughness', rough)
    _alpha_mode(m, True)
    m.diffuse_color = (*lin3(rgb), alpha)
    MAT[name] = m
    MATAPP[name] = {'type': 'transparent', 'alpha': alpha, 'rgb': [round(c, 4) for c in rgb]}
    return m


def mat_emission(name, rgb, strength=4.0):
    if name in MAT:
        return MAT[name]
    m, nt, bs, out = _new_mat(name)
    em = nt.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = _rgb4(rgb)
    em.inputs['Strength'].default_value = strength
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    nt.nodes.remove(bs)
    m.diffuse_color = _rgb4(rgb)
    MAT[name] = m
    MATAPP[name] = {'type': 'emission', 'rgb': [round(c, 4) for c in rgb]}
    return m


def _avg_srgb(c1, c2, w=0.5):
    return [round(l2s(s2l(c1[i]) * (1 - w) + s2l(c2[i]) * w), 4) for i in range(3)]


def mat_proc(name, kind, c1, c2, scale=8.0, rough=0.7):
    if name in MAT:
        return MAT[name]
    m, nt, bs, out = _new_mat(name)
    dom = None
    if kind == 'checker':
        t = nt.nodes.new('ShaderNodeTexChecker')
        t.inputs['Color1'].default_value = _rgb4(c1)
        t.inputs['Color2'].default_value = _rgb4(c2)
        t.inputs['Scale'].default_value = scale
        nt.links.new(t.outputs['Color'], bs.inputs['Base Color'])
        dom = _avg_srgb(c1, c2)
    elif kind == 'brick':
        t = nt.nodes.new('ShaderNodeTexBrick')
        t.inputs['Color1'].default_value = _rgb4(c1)
        t.inputs['Color2'].default_value = _rgb4(c2)
        t.inputs['Mortar'].default_value = (0.75, 0.74, 0.70, 1.0)
        t.inputs['Scale'].default_value = scale
        nt.links.new(t.outputs['Color'], bs.inputs['Base Color'])
        dom = _avg_srgb(_avg_srgb(c1, c2), (0.87, 0.86, 0.84), 0.12)
    else:
        t = nt.nodes.new('ShaderNodeTexNoise' if kind == 'noise' else 'ShaderNodeTexVoronoi')
        t.inputs['Scale'].default_value = scale
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].color = _rgb4(c1)
        ramp.color_ramp.elements[1].color = _rgb4(c2)
        nt.links.new(t.outputs['Fac'] if kind == 'noise' else t.outputs['Distance'], ramp.inputs['Fac'])
        nt.links.new(ramp.outputs['Color'], bs.inputs['Base Color'])
        dom = _avg_srgb(c1, c2)
    _set(bs, 'Roughness', rough)
    m.diffuse_color = _rgb4(dom)
    MAT[name] = m
    MATAPP[name] = {'type': 'procedural', 'dominant_rgb': dom}
    return m


def mat_hair_gradient(name, c_root, c_tip):
    if name in MAT:
        return MAT[name]
    m, nt, bs, out = _new_mat(name)
    dom = _avg_srgb(c_root, c_tip)
    try:
        hi = nt.nodes.new('ShaderNodeHairInfo')
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].color = _rgb4(c_root)
        ramp.color_ramp.elements[1].color = _rgb4(c_tip)
        nt.links.new(hi.outputs['Intercept'], ramp.inputs['Fac'])
        nt.links.new(ramp.outputs['Color'], bs.inputs['Base Color'])
    except Exception:
        _set(bs, 'Base Color', _rgb4(dom))
    _set(bs, 'Roughness', 0.8)
    m.diffuse_color = _rgb4(dom)
    MAT[name] = m
    MATAPP[name] = {'type': 'procedural', 'dominant_rgb': dom}
    return m


# ---------------------------------------------------------------- mesh builders / object helpers
class MB:
    """small bmesh wrapper to compose many primitives into one mesh (optionally with per-face material index)"""

    def __init__(self):
        self.bm = bmesh.new()
        self.cur = 0

    def mat(self, idx):
        self.cur = idx
        return self

    def _m(self, c, rot=None, s=(1, 1, 1)):
        m = Matrix.Translation(c)
        if rot is not None:
            m = m @ (rot if isinstance(rot, Matrix) else Euler(rot).to_matrix().to_4x4())
        return m @ Matrix.Diagonal((s[0], s[1], s[2], 1.0))

    def _tag(self, n0):
        if self.cur:
            self.bm.faces.ensure_lookup_table()
            for f in self.bm.faces[n0:]:
                f.material_index = self.cur
        return self

    def box(self, c=(0, 0, 0), s=(1, 1, 1), rot=None):
        n0 = len(self.bm.faces)
        bmesh.ops.create_cube(self.bm, size=1.0, matrix=self._m(c, rot, s), calc_uvs=True)
        return self._tag(n0)

    def cyl(self, p0, p1, r, seg=8, r2=None, cap=True):
        n0 = len(self.bm.faces)
        p0 = Vector(p0)
        p1 = Vector(p1)
        d = p1 - p0
        q = d.to_track_quat('Z', 'Y')
        m = Matrix.Translation((p0 + p1) / 2) @ q.to_matrix().to_4x4()
        bmesh.ops.create_cone(self.bm, cap_ends=cap, cap_tris=False, segments=seg, radius1=r, radius2=(r if r2 is None else r2),
                              depth=d.length, matrix=m, calc_uvs=True)
        return self._tag(n0)

    def cone(self, c, r1, r2, h, seg=12, rot=None):
        n0 = len(self.bm.faces)
        bmesh.ops.create_cone(self.bm, cap_ends=True, cap_tris=False, segments=seg, radius1=r1, radius2=r2, depth=h,
                              matrix=self._m(c, rot), calc_uvs=True)
        return self._tag(n0)

    def sphere(self, c, r, u=12, v=8, s=(1, 1, 1)):
        n0 = len(self.bm.faces)
        bmesh.ops.create_uvsphere(self.bm, u_segments=u, v_segments=v, radius=r, matrix=self._m(c, None, s), calc_uvs=True)
        return self._tag(n0)

    def torus(self, c, R, r, nu=32, nv=10, rot=None):
        """torus built by hand (no bmesh op): ring radius R, tube radius r"""
        bm = self.bm
        m = self._m(c, rot)
        n0 = len(bm.faces)
        vs = []
        for i in range(nu):
            a = 2 * math.pi * i / nu
            row = []
            for j in range(nv):
                b = 2 * math.pi * j / nv
                x = (R + r * math.cos(b)) * math.cos(a)
                y = (R + r * math.cos(b)) * math.sin(a)
                z = r * math.sin(b)
                row.append(bm.verts.new(m @ Vector((x, y, z))))
            vs.append(row)
        for i in range(nu):
            for j in range(nv):
                bm.faces.new((vs[i][j], vs[(i + 1) % nu][j], vs[(i + 1) % nu][(j + 1) % nv], vs[i][(j + 1) % nv]))
        return self._tag(n0)

    def finish(self, name, smooth=False):
        me = bpy.data.meshes.new(name)
        self.bm.to_mesh(me)
        self.bm.free()
        if smooth:
            for p in me.polygons:
                p.use_smooth = True
        return me


def grid_mesh(name, nx, ny, sx, sy, zfun=None, uv_rect=(0, 0, 1, 1), plane='XY'):
    """numpy grid with UVs. zfun(X, Y)->Z (arrays). plane XY (normal +Z) or XZ (normal -Y)."""
    xs = np.linspace(-sx / 2, sx / 2, nx + 1, dtype=np.float32)
    ys = np.linspace(-sy / 2, sy / 2, ny + 1, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    Z = zfun(X, Y).astype(np.float32) if zfun is not None else np.zeros_like(X)
    if plane == 'XY':
        co = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    else:   # XZ plane: u along X, v along Z, thickness along Y
        co = np.stack([X.ravel(), Z.ravel(), Y.ravel()], axis=1)
    idx = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a = idx[:-1, :-1].ravel()
    b = idx[:-1, 1:].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[1:, :-1].ravel()
    faces = np.stack([a, b, c, d], axis=1)
    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], faces.tolist())
    u0, v0, u1, v1 = uv_rect
    U = u0 + (X - xs[0]) / max(sx, 1e-6) * (u1 - u0)
    V = v0 + (Y - ys[0]) / max(sy, 1e-6) * (v1 - v0)
    uvl = me.uv_layers.new(name='UVMap')
    loops = faces.ravel()
    uv = np.stack([U.ravel()[loops], V.ravel()[loops]], axis=1).astype(np.float32)
    uvl.data.foreach_set('uv', uv.ravel())
    return me


def ring_mesh(name, r0, r1, nt, nr, uv_tile=(8, 1)):
    th = np.linspace(0, 2 * math.pi, nt, endpoint=False, dtype=np.float32)
    rr = np.linspace(r0, r1, nr + 1, dtype=np.float32)
    T, R = np.meshgrid(th, rr)
    co = np.stack([(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel(), np.zeros(T.size, np.float32)], axis=1)
    idx = np.arange(nt * (nr + 1)).reshape(nr + 1, nt)
    a = idx[:-1, :].ravel()
    b = idx[:-1, :]
    b = np.roll(idx[:-1, :], -1, axis=1).ravel()
    c = np.roll(idx[1:, :], -1, axis=1).ravel()
    d = idx[1:, :].ravel()
    faces = np.stack([a, b, c, d], axis=1)
    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], faces.tolist())
    uvl = me.uv_layers.new(name='UVMap')
    Uv = (T / (2 * math.pi) * uv_tile[0]).ravel()
    Vv = ((R - r0) / (r1 - r0) * uv_tile[1]).ravel()
    loops = faces.ravel()
    uv = np.stack([Uv[loops], Vv[loops]], axis=1).astype(np.float32)
    uvl.data.foreach_set('uv', uv.ravel())
    return me


# ---------------------------------------------------------------- registry of what each object is (for the manifest)
META = {}       # object name -> dict


def reg(ob, tech='mesh', export=True, why='', app=None, split=None, **kw):
    META[ob.name] = dict(tech=tech, export=bool(export), why=why, app=app, split=split, **kw)
    return ob


def ncol(name, parent, hide_viewport=False, hide_render=False):
    c = bpy.data.collections.new(name)
    parent.children.link(c)
    c.hide_viewport = hide_viewport
    c.hide_render = hide_render
    return c


def emp(name, coll, loc=(0, 0, 0), rot=(0, 0, 0), sc=(1, 1, 1), parent=None, size=1.0, shape='PLAIN_AXES',
        tech='empty (transform node)', why='Empty: no geometry'):
    ob = bpy.data.objects.new(name, None)
    ob.empty_display_type = shape
    ob.empty_display_size = size
    coll.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = rot
    ob.scale = sc
    if parent is not None:
        ob.parent = parent
    reg(ob, tech, export=False, why=why, app={'type': 'none'})
    return ob


def mk(name, data, coll, loc=(0, 0, 0), rot=(0, 0, 0), sc=(1, 1, 1), parent=None, mat=None, tech='mesh', export=True,
       why='', app=None, objmat=None, **kw):
    ob = bpy.data.objects.new(name, data)
    coll.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = rot
    ob.scale = sc
    if parent is not None:
        ob.parent = parent
    if mat is not None and hasattr(data, 'materials') and len(data.materials) == 0:
        data.materials.append(mat)
    if objmat is not None:
        if len(data.materials) == 0:
            data.materials.append(objmat)
        ob.material_slots[0].link = 'OBJECT'
        ob.material_slots[0].material = objmat
    reg(ob, tech, export, why, app, **kw)
    return ob


def link_also(ob, coll):
    coll.objects.link(ob)


def hide_in_viewlayer(ob, view_layer):
    ob.hide_set(True, view_layer=view_layer)


# ---------------------------------------------------------------- animation / drivers / constraints helpers
def key_loc(ob, frame, idx, value):
    ob.location[idx] = value
    ob.keyframe_insert('location', index=idx, frame=frame)


def key_rot(ob, frame, idx, value):
    ob.rotation_euler[idx] = value
    ob.keyframe_insert('rotation_euler', index=idx, frame=frame)


def key_scale(ob, frame, idx, value):
    ob.scale[idx] = value
    ob.keyframe_insert('scale', index=idx, frame=frame)


def add_driver(idobj, path, index, expr, variables=()):
    fc = idobj.driver_add(path, index) if index is not None and index >= 0 else idobj.driver_add(path)
    for m in list(fc.modifiers):
        fc.modifiers.remove(m)
    d = fc.driver
    d.type = 'SCRIPTED'
    d.expression = expr
    for vname, kind, tgt, extra in variables:
        v = d.variables.new()
        v.name = vname
        if kind == 'LOC':
            v.type = 'TRANSFORMS'
            t = v.targets[0]
            t.id = tgt
            t.transform_type = extra
            t.transform_space = 'WORLD_SPACE'
        elif kind == 'PROP':
            v.type = 'SINGLE_PROP'
            t = v.targets[0]
            t.id_type = 'OBJECT'
            t.id = tgt
            t.data_path = extra
    return fc


def add_child_of(ob, target, upright_ref=None):
    con = ob.constraints.new('CHILD_OF')
    con.name = 'ChildOf'
    con.target = target
    bpy.context.view_layer.update()
    con.inverse_matrix = target.matrix_world.inverted()
    return con


def set_gn_input(mod, ident, value):
    if hasattr(mod, 'properties'):      # Blender 5.x
        getattr(mod.properties.inputs, ident).value = value
    else:
        mod[ident] = value


def gn_ident(tree, name):
    for it in tree.interface.items_tree:
        if it.item_type == 'SOCKET' and it.in_out == 'INPUT' and it.name == name:
            return it.identifier
    raise KeyError(name)


def add_gn(ob, tree, values, name='GeometryNodes'):
    mod = ob.modifiers.new(name, 'NODES')
    mod.node_group = tree
    for k, v in values.items():
        set_gn_input(mod, gn_ident(tree, k), v)
    return mod


def S(node, name, out=False):
    L = node.outputs if out else node.inputs
    for s in L:
        if s.name == name and s.enabled:
            return s
    for s in L:
        if s.name == name:
            return s
    raise KeyError(name)


def _fcurves_of(idb):
    ad = getattr(idb, 'animation_data', None)
    if ad is None or ad.action is None:
        return []
    act = ad.action
    if hasattr(act, 'fcurves'):                  # Blender 4.x
        return list(act.fcurves)
    out = []                                     # Blender 5.x: layered actions -> strips -> channelbags
    for layer in act.layers:
        for strip in layer.strips:
            for cb in strip.channelbags:
                out += list(cb.fcurves)
    return out


def make_linear(idb):
    """constant-speed motion: every keyframe of this ID gets LINEAR interpolation"""
    for fc in _fcurves_of(idb):
        for kp in fc.keyframe_points:
            kp.interpolation = 'LINEAR'


# ---------------------------------------------------------------- geometry-node groups
def _gn_tree(name, inputs):
    t = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    I = t.interface
    I.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    for nm, ty, dv in inputs:
        s = I.new_socket(nm, in_out='INPUT', socket_type=ty)
        if dv is not None:
            try:
                s.default_value = dv
            except Exception:
                pass
    I.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gi = t.nodes.new('NodeGroupInput')
    go = t.nodes.new('NodeGroupOutput')
    return t, gi, go


class _NB:
    def __init__(self, t):
        self.t = t
        self.N = t.nodes
        self.L = t.links

    def new(self, idn, **kw):
        n = self.N.new(idn)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def lk(self, a, b):
        self.L.new(a, b)

    def math(self, op, a=None, b=None):
        n = self.new('ShaderNodeMath', operation=op)
        for i, v in ((0, a), (1, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                self.lk(v, n.inputs[i])
        return n.outputs[0]

    def xyz(self, x=None, y=None, z=None):
        n = self.new('ShaderNodeCombineXYZ')
        for nm, v in (('X', x), ('Y', y), ('Z', z)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[nm].default_value = v
            else:
                self.lk(v, n.inputs[nm])
        return n.outputs['Vector']

    def transform(self, geo, trans=None, rot=None, scale=None):
        n = self.new('GeometryNodeTransform')
        self.lk(geo, S(n, 'Geometry'))
        for nm, v in (('Translation', trans), ('Rotation', rot), ('Scale', scale)):
            if v is None:
                continue
            if isinstance(v, tuple):
                S(n, nm).default_value = v
            else:
                self.lk(v, S(n, nm))
        return n.outputs['Geometry']


def make_building_tree():
    """procedural building: footprint face (object mesh) -> Extrude Mesh -> Mesh Boolean (window/door cutters)
    + roof slab, UVs written by Store Named Attribute, materials from modifier inputs"""
    t, gi, go = _gn_tree('GN_Building', [('Width', 'NodeSocketFloat', 10.0), ('Depth', 'NodeSocketFloat', 8.0),
                                         ('Height', 'NodeSocketFloat', 6.0), ('Cols', 'NodeSocketInt', 4),
                                         ('Wall Material', 'NodeSocketMaterial', None), ('Roof Material', 'NodeSocketMaterial', None)])
    b = _NB(t)
    ext = b.new('GeometryNodeExtrudeMesh', mode='FACES')
    b.lk(gi.outputs['Geometry'], S(ext, 'Mesh'))
    b.lk(b.xyz(z=gi.outputs['Height']), S(ext, 'Offset'))
    S(ext, 'Offset Scale').default_value = 1.0
    grid = b.new('GeometryNodeMeshGrid')
    b.lk(gi.outputs['Cols'], S(grid, 'Vertices X'))
    S(grid, 'Vertices Y').default_value = 2
    b.lk(b.math('MULTIPLY', gi.outputs['Width'], 0.8), S(grid, 'Size X'))
    b.lk(b.math('MULTIPLY', gi.outputs['Height'], 0.5), S(grid, 'Size Y'))
    rotg = b.transform(grid.outputs['Mesh'], rot=(math.pi / 2, 0, 0))
    lift = b.math('MULTIPLY', gi.outputs['Height'], 0.5)
    dh = b.math('MULTIPLY', gi.outputs['Depth'], 0.5)
    dn = b.math('MULTIPLY', gi.outputs['Depth'], -0.5)
    front = b.transform(rotg, trans=b.xyz(y=dh, z=lift))
    back = b.transform(rotg, trans=b.xyz(y=dn, z=lift))
    jn = b.new('GeometryNodeJoinGeometry')
    b.lk(front, jn.inputs['Geometry'])
    b.lk(back, jn.inputs['Geometry'])
    mp = b.new('GeometryNodeMeshToPoints', mode='VERTICES')
    b.lk(jn.outputs['Geometry'], S(mp, 'Mesh'))
    cube = b.new('GeometryNodeMeshCube')
    S(cube, 'Size').default_value = (1.2, 1.0, 1.4)
    iop = b.new('GeometryNodeInstanceOnPoints')
    b.lk(mp.outputs['Points'], S(iop, 'Points'))
    b.lk(cube.outputs['Mesh'], S(iop, 'Instance'))
    real = b.new('GeometryNodeRealizeInstances')
    b.lk(iop.outputs['Instances'], S(real, 'Geometry'))
    door = b.new('GeometryNodeMeshCube')
    S(door, 'Size').default_value = (1.6, 1.0, 2.4)
    doorp = b.transform(door.outputs['Mesh'], trans=b.xyz(y=dn, z=1.2))
    cutters = b.new('GeometryNodeJoinGeometry')
    b.lk(real.outputs['Geometry'], cutters.inputs['Geometry'])
    b.lk(doorp, cutters.inputs['Geometry'])
    bo = b.new('GeometryNodeMeshBoolean', operation='DIFFERENCE', solver='EXACT')
    b.lk(ext.outputs['Mesh'], S(bo, 'Mesh 1'))
    b.lk(cutters.outputs['Geometry'], S(bo, 'Mesh 2'))
    pos = b.new('GeometryNodeInputPosition')
    sep = b.new('ShaderNodeSeparateXYZ')
    b.lk(pos.outputs['Position'], sep.inputs['Vector'])
    u = b.math('MULTIPLY', b.math('ADD', sep.outputs['X'], sep.outputs['Y']), 0.2)
    v = b.math('MULTIPLY', sep.outputs['Z'], 0.2)
    st = b.new('GeometryNodeStoreNamedAttribute', data_type='FLOAT2', domain='CORNER')
    b.lk(bo.outputs['Mesh'], S(st, 'Geometry'))
    S(st, 'Name').default_value = 'UVMap'
    b.lk(b.xyz(u, v), S(st, 'Value'))
    sm = b.new('GeometryNodeSetMaterial')
    b.lk(st.outputs['Geometry'], S(sm, 'Geometry'))
    b.lk(gi.outputs['Wall Material'], S(sm, 'Material'))
    roof = b.new('GeometryNodeMeshCube')
    b.lk(b.xyz(b.math('ADD', gi.outputs['Width'], 0.8), b.math('ADD', gi.outputs['Depth'], 0.8), 0.4), S(roof, 'Size'))
    rt = b.transform(roof.outputs['Mesh'], trans=b.xyz(z=b.math('ADD', gi.outputs['Height'], 0.2)))
    rm = b.new('GeometryNodeSetMaterial')
    b.lk(rt, S(rm, 'Geometry'))
    b.lk(gi.outputs['Roof Material'], S(rm, 'Material'))
    fin = b.new('GeometryNodeJoinGeometry')
    b.lk(sm.outputs['Geometry'], fin.inputs['Geometry'])
    b.lk(rm.outputs['Geometry'], fin.inputs['Geometry'])
    b.lk(fin.outputs['Geometry'], go.inputs['Geometry'])
    return t


def make_lantern_tree(realize):
    """line of points -> Instance on Points (Object Info of a lantern object); optionally Realize Instances"""
    t, gi, go = _gn_tree('GN_Lanterns_Realized' if realize else 'GN_Lanterns_Instanced',
                         [('Count', 'NodeSocketInt', 12), ('Spacing', 'NodeSocketFloat', 2.5), ('Lantern', 'NodeSocketObject', None)])
    b = _NB(t)
    line = b.new('GeometryNodeMeshLine', mode='OFFSET')
    b.lk(gi.outputs['Count'], S(line, 'Count'))
    b.lk(b.xyz(x=gi.outputs['Spacing']), S(line, 'Offset'))
    mp = b.new('GeometryNodeMeshToPoints', mode='VERTICES')
    b.lk(line.outputs['Mesh'], S(mp, 'Mesh'))
    oi = b.new('GeometryNodeObjectInfo')
    oi.transform_space = 'ORIGINAL'
    b.lk(gi.outputs['Lantern'], S(oi, 'Object'))
    S(oi, 'As Instance').default_value = True
    idx = b.new('GeometryNodeInputIndex')
    fr = b.math('FRACT', b.math('MULTIPLY', idx.outputs['Index'], 0.37))
    sc = b.math('ADD', b.math('MULTIPLY', fr, 0.5), 0.75)
    iop = b.new('GeometryNodeInstanceOnPoints')
    b.lk(mp.outputs['Points'], S(iop, 'Points'))
    b.lk(oi.outputs['Geometry'], S(iop, 'Instance'))
    b.lk(b.xyz(sc, sc, sc), S(iop, 'Scale'))
    if realize:
        real = b.new('GeometryNodeRealizeInstances')
        b.lk(iop.outputs['Instances'], S(real, 'Geometry'))
        b.lk(real.outputs['Geometry'], go.inputs['Geometry'])
    else:
        b.lk(iop.outputs['Instances'], go.inputs['Geometry'])
    return t


def make_hair_to_mesh_tree():
    """Curves object -> Curve to Mesh with a small triangular profile (grass blades become real mesh)"""
    t, gi, go = _gn_tree('GN_HairToMesh', [('Blade Radius', 'NodeSocketFloat', 0.012)])
    b = _NB(t)
    circ = b.new('GeometryNodeCurvePrimitiveCircle')
    S(circ, 'Resolution').default_value = 3
    b.lk(gi.outputs['Blade Radius'], S(circ, 'Radius'))
    spl = b.new('GeometryNodeSplineParameter')
    rad = b.math('MULTIPLY', b.math('SUBTRACT', 1.0, spl.outputs['Factor']), 1.0)
    setr = b.new('GeometryNodeSetCurveRadius')
    b.lk(gi.outputs['Geometry'], S(setr, 'Curve'))
    b.lk(rad, S(setr, 'Radius'))
    c2m = b.new('GeometryNodeCurveToMesh')
    b.lk(setr.outputs['Curve'], S(c2m, 'Curve'))
    b.lk(circ.outputs['Curve'], S(c2m, 'Profile Curve'))
    b.lk(c2m.outputs['Mesh'], go.inputs['Geometry'])
    return t


# ---------------------------------------------------------------- library file (linked from festival.blend)
LIB_PATH = None


def build_library():
    """writes lib_props.blend: food truck / porta-toilet / dumpster collections with textured materials"""
    global LIB_PATH
    LIB_PATH = os.path.join(OUT, 'lib_props.blend')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    reset_data_caches()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=LIB_PATH)
    scn = bpy.context.scene
    scn.name = 'LibScene'
    # --- food truck
    mats = dict(body=mat_image('M_Truck_Body', 'facade_03_1k', rough=0.5, metal=0.3),
                wheel=mat_color('M_Truck_Wheel', (0.05, 0.05, 0.05), rough=0.9),
                awn=mat_image('M_Truck_Awning', 'awning_05_512', rough=0.9),
                sign=mat_image('M_Truck_Sign', 'sign_03_512', rough=0.6),
                cab=mat_color('M_Truck_Cab', C('white'), rough=0.4))
    col = bpy.data.collections.new('LIB_FoodTruck')
    scn.collection.children.link(col)
    mb = MB().box((0, 0, 1.45), (5.6, 2.3, 2.2)).finish('FT_Body_mesh')
    mb.materials.append(mats['body'])
    body = bpy.data.objects.new('FT_Body', mb)
    col.objects.link(body)
    cab = MB().box((3.5, 0, 1.0), (1.6, 2.2, 1.3)).finish('FT_Cab_mesh')
    cab.materials.append(mats['cab'])
    cobj = bpy.data.objects.new('FT_Cab', cab)
    col.objects.link(cobj)
    cobj.parent = body
    wm = MB().cyl((0, -0.15, 0), (0, 0.15, 0), 0.46, 18).finish('FT_Wheel_mesh')
    wm.materials.append(mats['wheel'])
    for i, (x, y) in enumerate([(-1.8, -1.1), (-1.8, 1.1), (2.3, -1.1), (2.3, 1.1)]):
        w = bpy.data.objects.new('FT_Wheel_%d' % i, wm)
        col.objects.link(w)
        w.parent = body
        w.location = (x, y, 0.46)
        w.rotation_euler = (math.pi / 2, 0, 0) if False else (0, 0, 0)
    aw = grid_mesh('FT_Awning_mesh', 10, 4, 3.6, 1.2, zfun=lambda X, Y: -0.15 * (Y + 0.6) / 1.2)
    aw.materials.append(mats['awn'])
    ao = bpy.data.objects.new('FT_Awning', aw)
    col.objects.link(ao)
    ao.parent = body
    ao.location = (-0.4, -1.75, 2.35)
    sg = grid_mesh('FT_Sign_mesh', 1, 1, 2.2, 0.7, plane='XZ')
    sg.materials.append(mats['sign'])
    so = bpy.data.objects.new('FT_Sign', sg)
    col.objects.link(so)
    so.parent = body
    so.location = (-0.4, -1.17, 2.9)
    # --- porta-toilet
    col2 = bpy.data.collections.new('LIB_PortaToilet')
    scn.collection.children.link(col2)
    c1 = mat_color('M_PT_Cabin', (0.20, 0.55, 0.85), rough=0.5)
    c2 = mat_color('M_PT_Door', (0.95, 0.95, 0.95), rough=0.5)
    c3 = mat_image('M_PT_Roof', 'roof_tiles_02_1k', rough=0.8)
    pc = MB().box((0, 0, 1.1), (1.2, 1.2, 2.2)).finish('PT_Cabin_mesh')
    pc.materials.append(c1)
    cab2 = bpy.data.objects.new('PT_Cabin', pc)
    col2.objects.link(cab2)
    pdm = MB().box((0, 0, 0), (0.9, 0.05, 1.9)).finish('PT_Door_mesh')
    pdm.materials.append(c2)
    pd = bpy.data.objects.new('PT_Door', pdm)
    col2.objects.link(pd)
    pd.parent = cab2
    pd.location = (0, -0.62, 1.0)
    prm = MB().box((0, 0, 0), (1.35, 1.35, 0.12)).finish('PT_Roof_mesh')
    prm.materials.append(c3)
    pr = bpy.data.objects.new('PT_Roof', prm)
    col2.objects.link(pr)
    pr.parent = cab2
    pr.location = (0, 0, 2.26)
    # --- dumpster
    col3 = bpy.data.collections.new('LIB_Dumpster')
    scn.collection.children.link(col3)
    d1 = mat_color('M_DS_Body', (0.12, 0.35, 0.18), rough=0.6, metal=0.4)
    d2 = mat_color('M_DS_Lid', (0.08, 0.08, 0.09), rough=0.7)
    dm = MB().box((0, 0, 0.6), (1.8, 1.0, 1.2)).finish('DS_Body_mesh')
    dm.materials.append(d1)
    db = bpy.data.objects.new('DS_Body', dm)
    col3.objects.link(db)
    lm = MB().box((0, 0, 0), (1.85, 1.05, 0.08)).finish('DS_Lid_mesh')
    lm.materials.append(d2)
    dl = bpy.data.objects.new('DS_Lid', lm)
    col3.objects.link(dl)
    dl.parent = db
    dl.location = (0, 0, 1.24)
    try:
        bpy.ops.file.make_paths_relative()
    except Exception as e:
        log('lib make_paths_relative:', e)
    bpy.ops.wm.save_as_mainfile(filepath=LIB_PATH, compress=True, relative_remap=True)
    log('library written', LIB_PATH)
    reset_data_caches()


def obj_app(o, default):
    """オブジェクト自身のスロットの材質から、manifest の見た目を取る(コレクションの先頭オブジェクトの値を全員に使わない)"""
    try:
        for sl in o.material_slots:
            if sl.material is not None and sl.material.name in MATAPP:
                return MATAPP[sl.material.name]
    except Exception:
        pass
    return default


def leaf_app(col):
    """コレクション内の各オブジェクトの見た目(名前 -> appearance)。リンクした複製の元は、シーンのオブジェクトではなく行が無いので、行に載せる"""
    return {o.name: obj_app(o, None) for o in col.all_objects if obj_app(o, None) is not None}


def build_library_use():
    scn, vl, cl = W['scn'], W['vl_final'], W['c']['lib']
    fr = W['festival_root']
    with bpy.data.libraries.load(LIB_PATH, link=True, relative=True) as (src, dst):
        dst.collections = [n for n in src.collections if n.startswith('LIB_')]
    lcs = {c.name: c for c in dst.collections}
    truck, toilet, dump = lcs['LIB_FoodTruck'], lcs['LIB_PortaToilet'], lcs['LIB_Dumpster']
    leaf = {'LIB_FoodTruck': 8, 'LIB_PortaToilet': 3, 'LIB_Dumpster': 2}
    lapp = {'LIB_FoodTruck': MATAPP['M_Truck_Body'], 'LIB_PortaToilet': MATAPP['M_PT_Cabin'], 'LIB_Dumpster': MATAPP['M_DS_Body']}
    # linked-only collection instances (no override)
    k = 0
    for nm, col, pts, rz in [('FoodTruck_Linked', truck, [(-45, -135, 0), (-30, -135, 0), (30, -135, 0)], 0.0),
                             ('PortaToilet_Linked', toilet, [(-88 + 1.5 * i, -62, 0) for i in range(5)], 0.1),
                             ('Dumpster_Linked', dump, [(70, -120, 0), (73, -120, 0)], 0.5)]:
        for i, p in enumerate(pts):
            e = emp('%s_%d' % (nm, i), cl, loc=p, rot=(0, 0, rz), parent=fr, size=1.0, shape='CUBE')
            e.instance_type = 'COLLECTION'
            e.instance_collection = col
            META[e.name].update(tech='collection instance of a LINKED library collection (%s from lib_props.blend)' % col.name, export=True,
                                why='linked library content instanced by an Empty', app=lapp[col.name], inst_leaf=leaf[col.name],
                                app_by_src=leaf_app(col))
    # library overrides: whole hierarchy made local-editable, then moved / hidden parts
    for lcol, loc, rz, sc in [(truck, (-60, -135, 0), 0.0, 1.0), (toilet, (-95, -62, 0), 0.0, 1.25), (dump, (66, -120, 0), 1.2, 1.4)]:
        ov = lcol.override_hierarchy_create(scn, vl)
        for c in list(scn.collection.children):
            if c == ov:
                scn.collection.children.unlink(ov)
        cl.children.link(ov)
        objs = list(ov.all_objects)
        root = [o for o in objs if o.parent is None][0]
        root.location = loc
        root.rotation_euler = (0, 0, rz)
        root.scale = (sc, sc, sc)
        for o in objs:
            reg(o, 'LIBRARY OVERRIDE of %s (root moved/rotated/scaled in this file)' % lcol.name, True,
                'object of an overridden library collection', obj_app(o, lapp[lcol.name]))
        if lcol is toilet:
            door = [o for o in objs if o.name == 'PT_Door'][0]
            door.hide_viewport = True
            META[door.name].update(export=False, why='the override hides this child (monitor icon) - a property override on library data')
            door.name = door.name
        W.setdefault('overrides', []).append(ov)
    NOTES.append('Library: lib_props.blend is linked (relative path). 3 collections are used as linked collection instances (10 Empties) and each is ALSO '
                 'made a library override (Object > Library Override > Make): the override roots are moved/rotated/scaled, and in the porta-toilet override '
                 'the door child is hidden with the monitor icon (should_export=false). Original linked ID names equal the override names; manifest rows '
                 'cover local objects only (override objects), the linked originals are not scene objects.')
    log('library linked + overridden')


# ---------------------------------------------------------------- scene skeleton
W = {}          # build context (collections, roots, shared datablocks ...)
M = {}          # standard materials


def wmat(ob):
    """world matrix computed from basis matrices (no depsgraph needed); constraints are ignored"""
    m = ob.matrix_basis.copy()
    if ob.parent is not None:
        m = wmat(ob.parent) @ ob.matrix_parent_inverse @ m
    return m


def parent_keep(child, parent):
    """Ctrl+P style parenting: the child's loc/rot/scale stay as WORLD values (parent inverse matrix is set)"""
    child.parent = parent
    child.matrix_parent_inverse = wmat(parent).inverted()


def keep_world_parenting(ob):
    """give the child a NON-identity parent-inverse matrix while its world transform stays exactly the same
    (what Ctrl+P does): loc/rot/scale of the child then hold WORLD values"""
    Wm = wmat(ob)
    ob.matrix_parent_inverse = wmat(ob.parent).inverted()
    ob.matrix_basis = Wm


def lc_find(lc, name):
    if lc.name == name:
        return lc
    for ch in lc.children:
        r = lc_find(ch, name)
        if r is not None:
            return r
    return None


def init_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    reset_data_caches()
    META.clear()
    scn = bpy.context.scene
    scn.name = 'Festival'
    scn.frame_start = 1
    scn.frame_end = FRAME_END
    scn.render.fps = 24
    scn.unit_settings.system = 'METRIC'
    W['scn'] = scn
    bpy.context.preferences.filepaths.save_version = 0      # no .blend1 backup files next to the outputs (in-memory preference only)
    # save once so that every later image / library path can be made relative to festival.blend
    os.makedirs(OUT, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'festival.blend'))
    vl = scn.view_layers[0]
    vl.name = 'Final'
    W['vl_final'] = vl
    W['vl_layout'] = scn.view_layers.new('Layout')
    root = scn.collection
    W['root'] = root
    cn = {}
    for key, nm in [('terrain', '00_Terrain_Nature'), ('ms', '01_MainStage'), ('suba', '02_SubStage_A'), ('subb', '03_SubStage_B'),
                    ('village', '04_FoodVillage'), ('aud', '05_AudienceArea'), ('gnb', '06_Buildings_GN'), ('rides', '07_Rides_Moving'),
                    ('decor', '08_Decor_Cloth'), ('lib', '09_Library'), ('lights', '10_Lights_Camera')]:
        cn[key] = ncol(nm, root)
    for key, nm in [('ms_str', 'MS_Structure'), ('ms_lit', 'MS_Lighting'), ('ms_scr', 'MS_Screens'), ('ms_aud', 'MS_Audio'), ('ms_fx', 'MS_Effects')]:
        cn[key] = ncol(nm, cn['ms'])
    cn['src'] = ncol('SRC_Instances', root)
    cn['guides'] = ncol('X_Guides_Helpers', root)
    cn['proxy'] = ncol('X_Collision_Proxy', root, hide_viewport=True)
    cn['norender'] = ncol('X_NoRender', root, hide_render=True)
    cn['constr'] = ncol('X_Construction', root)
    cn['rehearsal'] = ncol('X_Rehearsal_Only', root)
    cn['cutters'] = ncol('X_Cutters', root)
    cn['misc'] = ncol('X_Misc_Roots', root)
    W['c'] = cn
    # view layer visibility: SRC excluded in both; Rehearsal only in 'Layout'; Construction eye-hidden in 'Final'
    for v in (W['vl_final'], W['vl_layout']):
        lc_find(v.layer_collection, 'SRC_Instances').exclude = True
    lc_find(W['vl_final'].layer_collection, 'X_Rehearsal_Only').exclude = True
    lc_find(W['vl_final'].layer_collection, 'X_Construction').hide_viewport = True
    W['festival_root'] = emp('FESTIVAL_ROOT', cn['misc'], size=3.0, shape='ARROWS', tech='empty (top of a 9-level parent chain)')
    log('scene skeleton ready')


def make_std_materials():
    T = lambda n, key, **kw: mat_image(n, key, **kw)
    M['ground'] = T('M_Ground', 'ground_4k', rough=1.0, tile=(6, 6))
    M['asphalt'] = T('M_Asphalt', 'asphalt_2k', rough=0.9, tile=(30, 2))
    M['pavement'] = T('M_Pavement', 'pavement_2k', rough=0.8, tile=(10, 10))
    M['concrete'] = T('M_Concrete', 'concrete_2k', rough=0.9, tile=(2, 2))
    M['truss'] = T('M_TrussSteel', 'truss_steel_2k', rough=0.4, metal=0.8)
    M['steel'] = mat_color('M_SteelDark', (0.30, 0.31, 0.34), rough=0.35, metal=0.9)
    M['black'] = mat_color('M_BlackMatte', C('black'), rough=0.9)
    M['stage_floor'] = T('M_StageFloor_4k', 'stage_floor_4k', rough=0.5)
    M['led'] = T('M_LED_Main_4k', 'led_wall_4k', rough=0.3, emit=2.0)
    M['led_a'] = T('M_LED_SubA', 'led_sub_a_1k', rough=0.3, emit=2.0)
    M['led_b'] = T('M_LED_SubB', 'led_sub_b_1k', rough=0.3, emit=2.0)
    M['spk'] = T('M_SpeakerCab', 'speaker_cab_1k', rough=0.7)
    M['cone'] = mat_color('M_SpeakerCone', (0.12, 0.12, 0.13), rough=0.6)
    M['bolt'] = mat_color('M_Bolt', C('steel'), rough=0.3, metal=1.0)
    M['fixture'] = mat_color('M_FixtureBody', (0.10, 0.10, 0.12), rough=0.5, metal=0.3)
    M['lens'] = mat_emission('M_LensGlow', (1.0, 0.96, 0.8), 6.0)
    M['flame'] = mat_emission('M_Flame', (1.0, 0.45, 0.08), 8.0)
    M['mirror'] = T('M_MirrorBall', 'mirror_tiles_1k', rough=0.05, metal=0.95)
    M['banner'] = mat_alpha_image('M_BannerMain_4k', 'banner_main_4k')
    M['title'] = mat_emission('M_TitleGlow', (1.0, 0.82, 0.15), 5.0)
    M['curtain'] = mat_color('M_Curtain', (0.55, 0.05, 0.10), rough=0.95)
    M['skirt'] = mat_color('M_StageSkirt', (0.04, 0.04, 0.05), rough=1.0)
    M['rubber'] = mat_color('M_Rubber', (0.08, 0.08, 0.08), rough=0.95)
    M['water'] = mat_transparent('M_PondWater', (0.10, 0.45, 0.60), alpha=0.55)
    M['glass'] = mat_transparent('M_GlassPane', (0.75, 0.90, 0.95), alpha=0.25)
    M['tent'] = T('M_TentCanvas_2k', 'tent_canvas_2k', rough=0.95)
    M['brick'] = T('M_BrickWall_2k', 'brick_wall_2k', rough=0.9)
    M['wood1'] = T('M_CounterWood1', 'counter_wood_01_1k', rough=0.7)
    M['barrier'] = T('M_BarrierMetal', 'barrier_metal_1k', rough=0.4, metal=0.9)
    M['chain'] = mat_alpha_image('M_ChainLink', 'chainlink_1k')
    M['marble'] = T('M_StatueMarble', 'statue_marble_1k', rough=0.25)
    M['leaf'] = mat_alpha_image('M_LeafCard', 'leaf_alpha_512')
    M['trunk'] = mat_color('M_Trunk', (0.30, 0.19, 0.10), rough=0.95)
    M['foliage'] = mat_proc('M_FoliageProc', 'noise', (0.07, 0.30, 0.08), (0.30, 0.55, 0.14), scale=12.0, rough=0.9)
    M['bush'] = mat_proc('M_BushProc', 'voronoi', (0.10, 0.34, 0.10), (0.35, 0.60, 0.20), scale=9.0, rough=0.9)
    M['grass_hair'] = mat_hair_gradient('M_GrassHair', (0.08, 0.22, 0.05), (0.55, 0.75, 0.22))
    M['neon'] = mat_alpha_image('M_NeonSign', 'neon_alpha_512')
    M['wire'] = mat_color('M_WireGray', (0.45, 0.45, 0.47), rough=0.5, metal=0.7)
    M['white'] = mat_color('M_WhitePaint', C('white'), rough=0.6)
    M['wood_proc'] = mat_proc('M_WoodProcBrick', 'brick', (0.45, 0.28, 0.15), (0.60, 0.40, 0.22), scale=6.0)
    M['checker'] = mat_proc('M_CheckerFloor', 'checker', (0.9, 0.9, 0.9), (0.15, 0.15, 0.2), scale=24.0, rough=0.4)
    M['gold'] = mat_color('M_Gold', (1.0, 0.77, 0.34), rough=0.25, metal=1.0)
    log('standard materials: %d' % len(MAT))


# ---------------------------------------------------------------- instance sources, people, terrain, nature
PEOPLE = []     # shared person meshes


def build_sources():
    c = W['c']
    # ---- 3-level nested collection instance: COL_Speaker -> COL_Driver -> COL_Bolt
    col_bolt = bpy.data.collections.new('COL_Bolt')            # not linked to any scene
    me = MB().cyl((0, 0, 0), (0, 0, 0.006), 0.026, 10).cyl((0, 0, 0.006), (0, 0, 0.02), 0.016, 6).finish('Bolt_mesh')
    mk('Bolt_Hex', me, col_bolt, mat=M['bolt'], tech='level-3 source of nested collection instance', export=False,
       why='instance source object in a collection that is linked to no scene')
    col_drv = bpy.data.collections.new('COL_Driver')           # not linked to any scene
    me = MB().cyl((0, 0, 0), (0, 0, 0.03), 0.23, 20).cone((0, 0, 0.09), 0.20, 0.07, 0.12, 20).finish('DriverCone_mesh')
    mk('Driver_Cone', me, col_drv, mat=M['cone'], tech='level-2 source of nested collection instance', export=False,
       why='instance source object in a collection that is linked to no scene')
    for i, (x, y) in enumerate([(-0.19, -0.19), (0.19, -0.19), (-0.19, 0.19), (0.19, 0.19)]):
        e = emp('Driver_BoltInst_%d' % i, col_drv, loc=(x, y, 0.03), size=0.05)
        e.instance_type = 'COLLECTION'
        e.instance_collection = col_bolt
        META[e.name]['tech'] = 'collection instance Empty inside COL_Driver (level 2 -> 3)'
        META[e.name]['why'] = 'instancer inside a collection that is linked to no scene (only reached through COL_Speaker)'
    col_spk = bpy.data.collections.new('COL_Speaker')
    c['src'].children.link(col_spk)
    col_spk.instance_offset = (0.0, -0.1, 0.05)       # non-zero collection instance offset
    me = MB().box((0, 0, 0), (0.62, 0.52, 0.42)).finish('SpeakerCab_mesh')
    mk('Speaker_Cabinet', me, col_spk, mat=M['spk'], tech='level-1 source of nested collection instance', export=False,
       why='object of SRC_Instances (excluded collection)')
    me = MB().box((0, 0, 0), (0.58, 0.02, 0.38)).finish('SpeakerGrille_mesh')
    mk('Speaker_Grille', me, col_spk, loc=(0, -0.27, 0), mat=M['black'], tech='level-1 source of nested collection instance', export=False,
       why='object of SRC_Instances (excluded collection)')
    for i, x in enumerate((-0.16, 0.16)):
        e = emp('Speaker_DriverInst_%d' % i, col_spk, loc=(x, -0.285, 0.0), rot=(math.pi / 2, 0, 0), size=0.1)
        e.instance_type = 'COLLECTION'
        e.instance_collection = col_drv
        META[e.name]['tech'] = 'collection instance Empty inside COL_Speaker (level 1 -> 2)'
        META[e.name]['why'] = 'instancer inside SRC_Instances (excluded collection)'
    W['col_spk'] = col_spk
    W['spk_leaf'] = 2 + 2 * (1 + 4)
    # ---- tree / bush sources for the particle systems
    col_trees = bpy.data.collections.new('COL_Trees')
    c['src'].children.link(col_trees)
    mb = MB()
    mb.mat(0).cyl((0, 0, 0), (0, 0, 3.2), 0.22, 8, r2=0.14)
    mb.mat(1).cone((0, 0, 4.4), 1.6, 0.05, 2.6, 12).cone((0, 0, 5.8), 1.2, 0.05, 2.2, 12).cone((0, 0, 7.0), 0.8, 0.02, 1.8, 12)
    me = mb.finish('TreePine_mesh')
    me.materials.append(M['trunk'])
    me.materials.append(M['foliage'])
    mk('Tree_Pine', me, col_trees, tech='particle instance source (collection)', export=False, why='source object inside SRC_Instances (excluded collection)')
    mb = MB()
    mb.mat(0).cyl((0, 0, 0), (0, 0, 2.6), 0.28, 8, r2=0.18)
    mb.mat(1).sphere((0, 0, 4.2), 2.0, 16, 10, (1, 1, 0.9))
    me = mb.finish('TreeRound_mesh')
    me.materials.append(M['trunk'])
    me.materials.append(M['foliage'])
    mk('Tree_Round', me, col_trees, tech='particle instance source (collection)', export=False, why='source object inside SRC_Instances (excluded collection)')
    mb = MB()
    mb.mat(0).cyl((0, 0, 0), (0, 0, 2.0), 0.18, 8, r2=0.12)
    mb.mat(1).sphere((0, 0, 4.6), 1.0, 14, 10, (1, 1, 2.2))
    me = mb.finish('TreePoplar_mesh')
    me.materials.append(M['trunk'])
    me.materials.append(M['foliage'])
    mk('Tree_Poplar', me, col_trees, tech='particle instance source (collection)', export=False, why='source object inside SRC_Instances (excluded collection)')
    W['col_trees'] = col_trees
    col_bushes = bpy.data.collections.new('COL_Bushes')
    c['src'].children.link(col_bushes)
    for i, (rr, sc) in enumerate([(0.7, (1, 1, 0.8)), (0.55, (1.4, 1, 0.9))]):
        me = MB().sphere((0, 0, 0.45), rr, 12, 8, sc).finish('BushMesh_%d' % i)
        mk('Bush_%d' % i, me, col_bushes, mat=M['bush'], tech='particle instance source (collection)', export=False,
           why='source object inside SRC_Instances (excluded collection)')
    W['col_bushes'] = col_bushes
    # lantern (source for the geometry-nodes instancer, hidden)
    me = MB().sphere((0, 0, 0), 0.22, 12, 8, (1, 1, 1.35)).cyl((0, 0, 0.26), (0, 0, 0.3), 0.06, 8).finish('LanternSrc_mesh')
    M['lantern'] = mat_emission('M_LanternWarm', (1.0, 0.55, 0.20), 4.0)
    me.materials.append(M['lantern'])
    lan = mk('Lantern_Source', me, c['guides'], loc=(0, 0, -50), tech='source object of geometry-nodes instancing (Object Info)', export=False,
             why='hidden on purpose (monitor icon): only used as the instance source', app={'type': 'emission', 'rgb': MATAPP['M_LanternWarm']['rgb']})
    lan.hide_viewport = True
    W['lantern_src'] = lan
    log('instance sources built')


def build_people_meshes():
    skins = [C('skin1'), C('skin2'), C('skin3')]
    for v in range(6):
        h = 0.92 + 0.05 * v
        raised = v in (1, 3, 5)
        mb = MB()
        mb.mat(0)
        mb.cyl((0, 0, 0.74 * h), (0, 0, 1.38 * h), 0.19, 14, r2=0.21)
        mb.cyl((-0.09, 0, 0.0), (-0.09, 0, 0.78 * h), 0.075, 10)
        mb.cyl((0.09, 0, 0.0), (0.09, 0, 0.78 * h), 0.075, 10)
        if raised:
            mb.cyl((-0.25, 0, 1.30 * h), (-0.40, 0, 1.88 * h), 0.055, 8)
            mb.cyl((0.25, 0, 1.30 * h), (0.40, 0, 1.88 * h), 0.055, 8)
        else:
            mb.cyl((-0.26, 0, 1.30 * h), (-0.31, 0, 0.82 * h), 0.055, 8)
            mb.cyl((0.26, 0, 1.30 * h), (0.31, 0, 0.82 * h), 0.055, 8)
        mb.mat(1).sphere((0, 0, 1.52 * h), 0.125, 16, 10)
        me = mb.finish('Person_mesh_%d' % v)
        me.materials.append(M.setdefault('cloth_default', mat_color('M_ClothDefault', C('gray'))))
        me.materials.append(mat_color('M_Skin_%d' % (v % 3 + 1), skins[v % 3], rough=0.7))
        PEOPLE.append(me)
    cm = []
    for k in range(6):
        cm.append(mat_image('M_ClothImg_%d' % (k + 1), 'cloth_%02d_256' % (k + 1), rough=0.9))
    for k in range(8):
        cm.append(mat_color('M_ClothCol_%d' % (k + 1), C(PAL_KEYS[(k * 3 + 1) % 12]), rough=0.9))
    W['cloth_mats'] = cm
    log('person meshes: %d verts each, %d cloth materials' % (len(PEOPLE[0].vertices), len(cm)))


def build_terrain():
    c = W['c']['terrain']
    n, size = 640, 300.0
    me = grid_mesh('Terrain_mesh', n, n, size, size)
    ob = mk('Terrain', me, c, mat=M['ground'], tech='big grid + Displace modifier (cloud texture) masked by a vertex group',
            why='ground of the venue', parent=W['festival_root'])
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    r = np.hypot(co[:, 0], co[:, 1])
    cheb = np.maximum(np.abs(co[:, 0]), np.abs(co[:, 1]))
    t = np.clip((r - 110.0) / 50.0, 0, 1)
    w = t * t * (3 - 2 * t)
    f = np.clip((cheb - 138.0) / 12.0, 0, 1)
    w = w * (1.0 - f * f * (3 - 2 * f))          # hills fade to 0 at the square border so the terrain meets the far ground
    vg = ob.vertex_groups.new(name='hills')
    q = np.round(w * 20).astype(np.int32)
    for lvl in range(1, 21):
        idx = np.nonzero(q == lvl)[0]
        if idx.size:
            vg.add(idx.tolist(), lvl / 20.0, 'REPLACE')
    tex = bpy.data.textures.new('TerrainClouds', 'CLOUDS')
    tex.noise_scale = 38.0
    tex.noise_depth = 3
    mod = ob.modifiers.new('Hills', 'DISPLACE')
    mod.texture = tex
    mod.strength = 10.0
    mod.mid_level = 0.35
    mod.vertex_group = 'hills'
    mod.direction = 'Z'
    mod.texture_coords = 'LOCAL'
    W['terrain'] = ob
    fg = grid_mesh('FarGround_mesh', 1, 1, 3000.0, 3000.0)
    mk('Far_Ground', fg, c, loc=(0, 0, -0.06), mat=mat_color('M_GroundFar', (0.20, 0.40, 0.14), rough=1.0),
       tech='huge plane (horizon filler)', why='far ground plane around the terrain', parent=W['festival_root'])
    # perimeter road + trails: flat grids snapped onto the terrain with Shrinkwrap (project along Z)
    ring = ring_mesh('PerimeterRoad_mesh', 131.0, 136.0, 360, 4, uv_tile=(40, 1))
    rd = mk('Perimeter_Road', ring, c, mat=M['asphalt'], tech='ring mesh + Shrinkwrap modifier (project onto the hilly terrain)',
            why='road that follows the terrain', parent=W['festival_root'])
    sw = rd.modifiers.new('Snap', 'SHRINKWRAP')
    sw.target = ob
    sw.wrap_method = 'PROJECT'
    sw.use_project_z = True
    sw.use_negative_direction = True
    sw.use_positive_direction = True
    sw.offset = 0.06
    for i, ang in enumerate((35, 215)):
        tr = grid_mesh('Trail_mesh_%d' % i, 40, 3, 30.0, 2.5, uv_rect=(0, 0, 12, 1))
        a = math.radians(ang)
        o2 = mk('Hill_Trail_%d' % (i + 1), tr, c, loc=(138 * math.cos(a), 138 * math.sin(a), 0), rot=(0, 0, a),
                mat=M['pavement'], tech='grid + Shrinkwrap modifier', why='trail projected onto hills', parent=W['festival_root'])
        s2 = o2.modifiers.new('Snap', 'SHRINKWRAP')
        s2.target = ob
        s2.wrap_method = 'PROJECT'
        s2.use_project_z = True
        s2.use_negative_direction = True
        s2.use_positive_direction = True
        s2.offset = 0.05
    # pond: transparent water with an animated Wave modifier
    wm = grid_mesh('Pond_mesh', 80, 56, 40.0, 28.0)
    pond = mk('Pond_Water', wm, c, loc=(-70, 92, 0.05), mat=M['water'], tech='subdivided plane + Wave modifier + transparent material',
              why='pond surface, alpha 0.55', parent=W['festival_root'])
    wv = pond.modifiers.new('Wave', 'WAVE')
    wv.height = 0.12
    wv.width = 1.6
    wv.narrowness = 3.0
    wv.speed = 0.35
    wv.time_offset = 0.0
    log('terrain: %d verts' % len(me.vertices))


def _scatter_particles(emitter, collection, count, seed, size=1.0, size_random=0.4):
    st = bpy.data.particles.new('PS_' + emitter.name)
    mod = emitter.modifiers.new('Scatter_' + emitter.name, 'PARTICLE_SYSTEM')
    ps = mod.particle_system
    ps.settings = st
    ps.seed = seed
    st.type = 'EMITTER'
    st.count = count
    st.frame_start = 1
    st.frame_end = 1
    st.lifetime = 5000
    st.emit_from = 'FACE'
    st.use_emit_random = True
    st.physics_type = 'NO'
    st.render_type = 'COLLECTION'
    st.instance_collection = collection
    st.use_collection_pick_random = True
    st.use_collection_count = False
    st.particle_size = size
    st.size_random = size_random
    st.use_rotations = True
    try:
        st.rotation_mode = 'GLOB_Z'
        st.rotation_factor_random = 1.0
        st.use_rotation_instance = True
    except Exception:
        pass
    st.normal_factor = 0.0
    return ps


def build_nature():
    c = W['c']['terrain']
    # --- tree scatter: emitter drawn OFF (hidden emitter) ---
    me = grid_mesh('TreeEmitterW_mesh', 12, 35, 24.0, 70.0)
    em = mk('Tree_Emitter_West', me, c, loc=(-112, 30, 0.02), mat=M['ground'], tech='particle system (collection instances), emitter NOT drawn',
            export=False, why='emitter object is not drawn (Show Instancer off for viewport and render); its particles are exported (see split row)',
            parent=W['festival_root'])
    em.show_instancer_for_viewport = False
    em.show_instancer_for_render = False
    _scatter_particles(em, W['col_trees'], 140, 3, 1.0, 0.45)
    META[em.name]['split'] = 'particles'
    META[em.name]['inst_leaf'] = 140
    # --- bush scatter: emitter drawn ON (single row) ---
    me = grid_mesh('BushEmitterE_mesh', 12, 35, 24.0, 70.0, uv_rect=(0, 0, 4, 10))
    em2 = mk('Bush_Bed_East', me, c, loc=(112, 30, 0.02), mat=mat_proc('M_FlowerBedProc', 'noise', (0.35, 0.22, 0.12), (0.18, 0.40, 0.14), scale=6.0),
             tech='particle system (collection instances), emitter drawn', why='flower bed drawn together with its scattered bushes', parent=W['festival_root'])
    _scatter_particles(em2, W['col_bushes'], 220, 5, 1.0, 0.5)
    META[em2.name]['inst_leaf'] = 220
    # --- third emitter: drawn in the viewport only (Show Instancer render off) ---
    me3 = grid_mesh('FlowerEmitterV_mesh', 6, 6, 10.0, 10.0)
    em3 = mk('Flower_Emitter_ViewportOnly', me3, c, loc=(48, -48, 0.02), mat=M['ground'],
             tech='particle system (collection instances), emitter drawn in viewport but NOT in render', export=False,
             why='emitter is hidden in the render (Show Instancer: render off) so it is not on screen AND in render; particles are exported (split row)',
             parent=W['festival_root'])
    em3.show_instancer_for_viewport = True
    em3.show_instancer_for_render = False
    _scatter_particles(em3, W['col_bushes'], 60, 11, 0.8, 0.3)
    META[em3.name]['split'] = 'particles'
    META[em3.name]['inst_leaf'] = 60
    # --- new-style hair (Curves objects) ---
    rng = np.random.default_rng(77)
    gm = M['grass_hair']

    def hair(name, x0, x1, y0, y1, n, hmin, hmax, surface=None, gn=None):
        cu = bpy.data.hair_curves.new(name)
        ob = bpy.data.objects.new(name, cu)
        c.objects.link(ob)
        ob.parent = W['festival_root']
        cu.add_curves([5] * n)
        px = rng.uniform(x0, x1, n)
        py = rng.uniform(y0, y1, n)
        h = rng.uniform(hmin, hmax, n)
        lean = rng.uniform(-0.25, 0.25, (n, 2)) * h[:, None]
        pts = np.zeros((n, 5, 3), np.float32)
        for k in range(5):
            t = k / 4.0
            pts[:, k, 0] = px + lean[:, 0] * t * t
            pts[:, k, 1] = py + lean[:, 1] * t * t
            pts[:, k, 2] = h * t
        cu.points.foreach_set('position', pts.reshape(-1))
        cu.materials.append(gm)
        if surface is not None:
            cu.surface = surface
        reg(ob, 'new hair: Curves object (%d strands x 5 points)' % n, True, 'grass lawn drawn as hair curves', MATAPP['M_GrassHair'], hair_strands=n)
        if gn is not None:
            # Curve to Mesh で本物のメッシュになった毛の上では、Hair Info の Intercept が 0(根元)になるので、材質は根元の色(カラーランプの先頭)で描かれる。
            # (viewport の表示色ではない。Blender 4.2 では、評価後のメッシュに材質が付かず、既定の灰色で描かれる)
            if bpy.app.version >= (5, 0, 0):
                e0 = [e for e in gm.node_tree.nodes if e.bl_idname == 'ShaderNodeValToRGB'][0].color_ramp.elements[0].color
                srgb = lambda v: 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055
                META[ob.name]['app'] = {'type': 'procedural', 'dominant_rgb': [round(srgb(float(e0[i])), 4) for i in range(3)]}
            else:
                META[ob.name]['app'] = {'type': 'none'}
            add_gn(ob, gn, {'Blade Radius': 0.012})
            META[ob.name]['tech'] += ' + Geometry Nodes (Curve to Mesh): evaluates to real mesh'
        return ob
    hair('Grass_Lawn_Audience', -48, 48, 10, 44, 30000, 0.22, 0.48, surface=W['terrain'])
    hair('Grass_Lawn_Plaza', -30, 30, -60, -5, 20000, 0.20, 0.40)
    hair('Grass_Verge_Village', -34, 34, -64, -62, 3000, 0.25, 0.55)
    W['gn_hair'] = make_hair_to_mesh_tree()
    hair('Grass_Blades_MeshGN', 30, 40, -60, -50, 1200, 0.30, 0.50, gn=W['gn_hair'])
    # --- statue plaza ---
    sp = bpy.data.meshes.new('StatueSphere')
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=192, v_segments=96, radius=2.4, calc_uvs=True)
    bm.to_mesh(sp)
    bm.free()
    for p in sp.polygons:
        p.use_smooth = True
    mk('Plaza_Statue_Sphere', sp, c, loc=(0, -50, 5.2), mat=M['marble'], tech='high-resolution UV sphere (smooth shaded)', why='plaza centrepiece',
       parent=W['festival_root'])
    pd = MB().cyl((0, 0, 0), (0, 0, 2.4), 1.8, 24, r2=1.4).finish('StatuePedestal_mesh')
    mk('Plaza_Statue_Pedestal', pd, c, loc=(0, -50, 0), mat=M['concrete'], tech='cylinder', why='pedestal', parent=W['festival_root'])
    fo = MB().torus((0, 0, 0.3), 6.5, 0.45, 48, 10).finish('FountainRing_mesh')
    mk('Plaza_Fountain_Ring', fo, c, loc=(0, -50, 0), mat=M['concrete'], tech='hand-built torus', why='fountain rim', parent=W['festival_root'])
    log('nature built')


# ---------------------------------------------------------------- shared stage kit
def truss_mesh(L=3.0, w=0.8, name='Truss3m'):
    mb = MB()
    h = w / 2
    cn = [(-h, -h), (h, -h), (h, h), (-h, h)]
    for (y, z) in cn:
        mb.cyl((-L / 2, y, z), (L / 2, y, z), 0.035, 8)
    bays = max(1, int(round(L / 0.75)))
    for i in range(bays):
        x0 = -L / 2 + i * L / bays
        x1 = x0 + L / bays
        for k in range(4):
            (y0, z0), (y1, z1) = cn[k], cn[(k + 1) % 4]
            if (i + k) % 2 == 0:
                mb.cyl((x0, y0, z0), (x1, y1, z1), 0.018, 6)
            else:
                mb.cyl((x0, y1, z1), (x1, y0, z0), 0.018, 6)
    for x in (-L / 2, L / 2):
        for k in range(4):
            (y0, z0), (y1, z1) = cn[k], cn[(k + 1) % 4]
            mb.cyl((x, y0, z0), (x, y1, z1), 0.02, 6)
    return mb.finish(name)


def fixture_meshes(tag):
    clamp = MB().box((0, 0, 0), (0.24, 0.14, 0.07)).cyl((-0.08, 0, 0), (-0.08, 0, 0.09), 0.025, 8).cyl((0.08, 0, 0), (0.08, 0, 0.09), 0.025, 8).finish('FxClamp_' + tag)
    yoke = MB().box((-0.19, 0, 0), (0.035, 0.1, 0.34)).box((0.19, 0, 0), (0.035, 0.1, 0.34)).box((0, 0, 0.16), (0.4, 0.1, 0.035)).finish('FxYoke_' + tag)
    head = MB().cyl((0, 0, 0.12), (0, 0, -0.30), 0.14, 24).cone((0, 0, 0.18), 0.14, 0.06, 0.12, 24).cyl((-0.15, 0, 0), (-0.19, 0, 0), 0.03, 8).cyl((0.15, 0, 0), (0.19, 0, 0), 0.03, 8).finish('FxHead_' + tag)
    lens = MB().cyl((0, 0, 0), (0, 0, -0.025), 0.125, 24).finish('FxLens_' + tag)
    clamp.materials.append(M['steel'])
    yoke.materials.append(M['fixture'])
    head.materials.append(M['fixture'])
    lens.materials.append(M['lens'])
    return clamp, yoke, head, lens


def spk_inst(name, coll, loc, rot=(0, 0, 0), sc=(1, 1, 1), parent=None):
    e = emp(name, coll, loc=loc, rot=rot, sc=sc, parent=parent, size=0.35, shape='CUBE')
    e.instance_type = 'COLLECTION'
    e.instance_collection = W['col_spk']
    META[e.name].update(tech='collection instance Empty: COL_Speaker > COL_Driver > COL_Bolt (3 levels nested)', export=True,
                        why='collection instance drawn in the scene', app=MATAPP['M_SpeakerCab'], inst_leaf=W['spk_leaf'])
    return e


def build_fixture(idx, coll, seg, tags, anim_kind, with_light=False):
    clamp_m, yoke_m, head_m, lens_m = tags
    cl = mk('Fx%02d_Clamp' % idx, clamp_m, coll, loc=(0, 0, -0.50), parent=seg, tech='mesh (parent depth 6)', why='fixture clamp')
    yk = mk('Fx%02d_Yoke' % idx, yoke_m, coll, loc=(0, 0, -0.2), parent=cl, tech='mesh (parent depth 7)', why='fixture yoke')
    hd = mk('Fx%02d_Head' % idx, head_m, coll, loc=(0, 0, -0.04), parent=yk, tech='mesh (parent depth 8), animated tilt', why='moving head')
    ln = mk('Fx%02d_Lens' % idx, lens_m, coll, loc=(0, 0, -0.30), parent=hd, tech='mesh (parent depth 9), emission', why='lens glow',
            app=MATAPP['M_LensGlow'])
    if anim_kind == 0:
        for f, v in ((1, -0.5 + 0.08 * (idx % 5)), (24, 0.6), (48, -0.5 + 0.08 * (idx % 5))):
            key_rot(hd, f, 0, v)
        META[hd.name]['tech'] += ' (keyframes on rotation X)'
    elif anim_kind == 1:
        add_driver(hd, 'rotation_euler', 0, 'sin(frame*0.13+%.2f)*0.7' % (idx * 0.7))
        META[hd.name]['tech'] += ' (driver on rotation X)'
    else:
        add_driver(yk, 'rotation_euler', 2, 'cos(frame*0.09+%.2f)*0.9' % (idx * 0.5))
        META[yk.name]['tech'] += ' (driver on rotation Z)'
    if with_light:
        ld = bpy.data.lights.new('FxSpot%02d' % idx, 'SPOT')
        ld.energy = 3000.0
        ld.spot_size = 0.5
        ld.color = PAL[PAL_KEYS[idx % 12]]
        lo = bpy.data.objects.new('Fx%02d_Spot' % idx, ld)
        coll.objects.link(lo)
        lo.parent = hd
        lo.location = (0, 0, -0.32)
        reg(lo, 'spot light', False, 'lights are not exported as geometry', {'type': 'none'})
    return hd


def make_wind(name, coll, loc, strength, noise, rot=(-math.pi / 2, 0, 0)):
    """force-field Empty (wind). Created through the operator because ob.field only exists after that."""
    n0 = set(bpy.data.objects.keys())
    bpy.ops.object.effector_add(type='WIND', location=loc, rotation=rot)
    ob = [o for o in bpy.data.objects if o.name not in n0][0]
    for c in list(ob.users_collection):
        c.objects.unlink(ob)
    coll.objects.link(ob)
    ob.name = name
    ob.field.strength = strength
    ob.field.noise = noise
    ob.parent = W['festival_root']
    reg(ob, 'force field Empty (wind) acting on the cloth simulations', False, 'force field: not geometry', {'type': 'none'})
    return ob


# ---------------------------------------------------------------- main stage
def build_main_stage():
    C_ = W['c']
    fr = W['festival_root']
    root = emp('MS_Root', C_['ms_str'], loc=(0, 72, 0), parent=fr, size=2.0, shape='ARROWS', tech='empty (level 2 of the parent chain)')
    W['ms_root'] = root
    rig = emp('MS_Rig', C_['ms_str'], parent=root, size=1.5, tech='empty (level 3)')
    W['ms_rig'] = rig
    # deck + runway (Bevel + Boolean modifiers with hidden cutter objects)
    deck_m = MB().box((0, 0, 0.8), (36, 16, 1.6)).finish('MS_Deck_mesh')
    deck = mk('MS_Deck', deck_m, C_['ms_str'], mat=M['stage_floor'], parent=root,
              tech='box + Bevel modifier + Boolean modifier (2 hidden cutters)', why='main stage deck with trap-door holes')
    bv = deck.modifiers.new('Bevel', 'BEVEL')
    bv.width = 0.06
    bv.segments = 2
    cutters = []
    for i, x in enumerate((-8, 8)):
        cm = MB().box((0, 0, 0), (2.0, 2.0, 1.2)).finish('TrapCutter_mesh_%d' % i)
        co_ = mk('Trap_Cutter_%s' % 'AB'[i], cm, C_['cutters'], loc=(x, -1.5, 1.6), parent=root, tech='Boolean cutter object (display: bounds)',
                 export=False, why='cutter for the Boolean modifier, hidden (monitor icon) and never rendered')
        co_.hide_viewport = True
        co_.display_type = 'BOUNDS'
        cutters.append(co_)
    bo = deck.modifiers.new('Trapdoors', 'BOOLEAN')
    bo.operation = 'DIFFERENCE'
    bo.object = cutters[0]
    bo2 = deck.modifiers.new('Trapdoors2', 'BOOLEAN')
    bo2.operation = 'DIFFERENCE'
    bo2.object = cutters[1]
    for md in (bo, bo2):
        try:
            md.solver = 'EXACT'
        except Exception:
            pass
    run_m = MB().box((0, 0, 0.7), (6, 18, 1.4)).finish('MS_Runway_mesh')
    mk('MS_Runway', run_m, C_['ms_str'], loc=(0, -17, 0), mat=M['stage_floor'], parent=root, tech='box', why='thrust runway')
    sk = MB().box((0, 0, 0.8), (36, 0.1, 1.6)).finish('MS_Skirt_mesh')
    mk('MS_Skirt_Front', sk, C_['ms_str'], loc=(0, -8.08, 0), mat=M['skirt'], parent=root, tech='box', why='black stage skirt')
    for sx in (-1, 1):
        wm_ = MB().box((0, 0, 3.0), (8, 10, 6)).finish('MS_Wing_mesh_%d' % sx)
        mk('MS_Wing_%s' % ('L' if sx < 0 else 'R'), wm_, C_['ms_str'], loc=(sx * 27, 2, 0), mat=M['concrete'], parent=root, tech='box', why='backstage building')
    # trusses: shared mesh, towers (vertical), roof grid, light bars
    tr3 = truss_mesh(3.0, 0.8, 'Truss3m_mesh')
    tr3.materials.append(M['truss'])
    W['truss3'] = tr3
    seg_count = 0
    towers = {}
    for ti, (x, y) in enumerate([(-19.5, -9), (19.5, -9), (-19.5, 9), (19.5, 9)]):
        t = emp('MS_Tower_%d' % ti, C_['ms_str'], loc=(x, y, 0), parent=rig, size=1.0, tech='empty (level 4)')
        for k in range(5):
            mk('MS_Tower_%d_Seg_%d' % (ti, k), tr3, C_['ms_str'], loc=(0, 0, 1.5 + 3 * k), rot=(0, -math.pi / 2, 0), parent=t,
               tech='shared-mesh truss segment (linked duplicate)', why='tower truss')
            seg_count += 1
    roof = emp('MS_Roof', C_['ms_str'], loc=(0, 0, 15.0), parent=rig, size=1.0, tech='empty (level 4)')
    W['ms_roof'] = roof
    for nm, y in (('Front', -9), ('Back', 9), ('MidA', -3), ('MidB', 3)):
        beam = emp('MS_Roof_%s' % nm, C_['ms_str'], loc=(0, y, 0), parent=roof, size=0.8, tech='empty (level 5)')
        for k in range(13):
            mk('MS_Roof_%s_Seg_%02d' % (nm, k), tr3, C_['ms_str'], loc=(-18 + 3 * k, 0, 0), parent=beam, tech='shared-mesh truss segment (linked duplicate)', why='roof truss')
            seg_count += 1
    for nm, x in (('L', -19.5), ('R', 19.5)):
        beam = emp('MS_Roof_Side%s' % nm, C_['ms_str'], loc=(x, 0, 0), parent=roof, size=0.8, tech='empty (level 5)')
        for k in range(6):
            mk('MS_Roof_Side%s_Seg_%d' % (nm, k), tr3, C_['ms_str'], loc=(0, -7.5 + 3 * k, 0), rot=(0, 0, math.pi / 2), parent=beam,
               tech='shared-mesh truss segment (linked duplicate)', why='roof side truss')
            seg_count += 1
    # lighting bars with 4-level fixture chains (parent depth up to 9)
    tags = fixture_meshes('MS')
    fxi = 0
    for bi, y in enumerate((-6.0, 0.0, 5.5)):
        bar = emp('MS_LightBar_%d' % bi, C_['ms_lit'], loc=(0, y, 12.2), parent=rig, size=0.8, tech='empty (level 4)')
        for k in range(13):
            seg = mk('MS_LightBar_%d_Seg_%02d' % (bi, k), tr3, C_['ms_lit'], loc=(-18 + 3 * k, 0, 0), parent=bar,
                     tech='shared-mesh truss segment (linked duplicate)', why='light bar truss')
            seg_count += 1
            if k < 12:
                build_fixture(fxi, C_['ms_lit'], seg, tags, fxi % 3, with_light=(fxi % 3 == 0))
                fxi += 1
        # hang points (thin rods)
    rod = MB().cyl((0, 0, 0), (0, 0, 2.8), 0.02, 6).finish('HangRod_mesh')
    rod.materials.append(M['steel'])
    for bi, y in enumerate((-6.0, 0.0, 5.5)):
        for x in (-16, 0, 16):
            mk('MS_HangRod_%d_%d' % (bi, int(x)), rod, C_['ms_lit'], loc=(x, y, 12.4), parent=rig, tech='mesh (shared)', why='hang rod')
    # LED walls
    def led(prefix, coll, parent, origin, cols, rows, pw, ph, mat, rotz=0.0):
        wall = emp(prefix + '_Wall', coll, loc=origin, rot=(0, 0, rotz), parent=parent, size=1.0, tech='empty (LED wall root)')
        for ci in range(cols):
            ce = emp('%s_Col_%02d' % (prefix, ci), coll, loc=((ci - (cols - 1) / 2) * pw, 0, 0), parent=wall, tech='empty (LED column)')
            for ri in range(rows):
                me = grid_mesh('%s_Panel_%d_%d_mesh' % (prefix, ci, ri), 6, 5, pw, ph, plane='XZ',
                               uv_rect=(ci / cols, ri / rows, (ci + 1) / cols, (ri + 1) / rows))
                mk('%s_Panel_%02d_%d' % (prefix, ci, ri), me, coll, loc=(0, 0, ri * ph + ph / 2), parent=ce, mat=mat,
                   tech='plane panel with its own UV window of one big image', why='LED panel (emissive image)')
    led('MS_LED_Main', C_['ms_scr'], rig, (0, 7.4, 2.2), 8, 4, 3.0, 2.5, M['led'])
    led('MS_LED_SideL', C_['ms_scr'], rig, (-27.5, -4.0, 4.0), 4, 3, 2.0, 2.4, M['led'], rotz=math.radians(-25))
    led('MS_LED_SideR', C_['ms_scr'], rig, (27.5, -4.0, 4.0), 4, 3, 2.0, 2.4, M['led'], rotz=math.radians(25))
    tk = grid_mesh('LED_Ticker_mesh', 60, 2, 30.0, 1.0, plane='XZ', uv_rect=(0, 0.2, 1, 0.3))
    t_ = mk('MS_LED_Ticker', tk, C_['ms_scr'], loc=(0, -8.15, 0.3), mat=M['led'], parent=root,
            tech='Build modifier (frame-dependent: partially built at frame %d)' % FRAME_OPEN, why='LED ticker strip revealed over time')
    bd = t_.modifiers.new('Build', 'BUILD')
    bd.frame_start = 1
    bd.frame_duration = 100
    # banner (alpha image, 4096 px) + 3D title text
    bn = grid_mesh('MS_Banner_mesh', 1, 1, 30.0, 3.4, plane='XZ')
    mk('MS_Banner_Main', bn, C_['ms_str'], loc=(0, -9.4, 13.4), mat=M['banner'], parent=root, tech='plane with alpha PNG (4096x4096)',
       why='hanging banner, cut-out shape by alpha')
    cu = bpy.data.curves.new('MS_Title_curve', 'FONT')
    cu.body = 'STAR FES 2026'
    cu.size = 2.0
    cu.extrude = 0.12
    cu.align_x = 'CENTER'
    cu.materials.append(M['title'])
    mk('MS_Title_Text', cu, C_['ms_str'], loc=(0, -8.2, 0.35), rot=(math.pi / 2, 0, 0), parent=root, tech='3D text (FONT object, extruded)',
       why='title lettering on the stage front', app=MATAPP['M_TitleGlow'])
    # PA: nested collection instances (hung arrays, subs, monitors, backline)
    for nm, x in (('L', -17.0), ('R', 17.0)):
        hang = emp('MS_PA_Hang_%s' % nm, C_['ms_aud'], loc=(x, -7.0, 14.6), parent=roof, size=0.5, tech='empty (level 5)')
        hang.location.z = -0.4
        for k in range(8):
            spk_inst('MS_PA_%s_%d' % (nm, k), C_['ms_aud'], loc=(0, 0, -0.55 * k), rot=(0.04 * k, 0, 0), parent=hang)
    for i, x in enumerate((-14, -11, -8, 8, 11, 14)):
        spk_inst('MS_Sub_%d' % i, C_['ms_aud'], loc=(x, -6.5, 2.3), sc=(1.7, 1.7, 1.7), parent=rig)
    for i in range(8):
        spk_inst('MS_Monitor_%d' % i, C_['ms_aud'], loc=(-11 + 3.1 * i, -7.4, 1.95), rot=(0, 0.45, 0), sc=(0.6, 0.6, 0.6), parent=rig)
    for i in range(6):
        spk_inst('MS_Backline_%d' % i, C_['ms_aud'], loc=(-6 + 2.4 * i, 5.5, 2.3), sc=(0.9, 0.9, 0.9), parent=rig)
    # drum riser + FX
    rs = MB().box((0, 0, 0.3), (6, 5, 0.6)).finish('MS_Riser_mesh')
    mk('MS_Drum_Riser', rs, C_['ms_str'], loc=(0, 2.5, 1.6), mat=M['skirt'], parent=rig, tech='box', why='drum riser')
    cannon = MB().cyl((0, 0, 0), (0, 0, 1.0), 0.16, 16).cyl((0, 0, 1.0), (0, 0, 1.12), 0.19, 16).finish('PyroCannon_mesh')
    cannon.materials.append(M['steel'])
    flame = MB().cone((0, 0, 0.5), 0.17, 0.0, 1.0, 16).finish('PyroFlame_mesh')
    flame.materials.append(M['flame'])
    for i, x in enumerate((-15, -10, -5, 5, 10, 15)):
        cn_ = mk('MS_Pyro_Cannon_%d' % i, cannon, C_['ms_fx'], loc=(x, -6.8, 1.6), parent=rig, tech='mesh (shared)', why='pyro cannon')
        fl = mk('MS_Pyro_Flame_%d' % i, flame, C_['ms_fx'], loc=(0, 0, 1.1), parent=cn_, tech='mesh, scale keyframed (flame pulse), emission',
                why='flame, scale animated: size at frame %d is the answer' % FRAME_OPEN, app=MATAPP['M_Flame'])
        for f, v in ((1, 0.05), (25, 1.5), (49, 0.3), (73, 1.5)):
            fl.scale = (v * 0.8, v * 0.8, v)
            fl.keyframe_insert('scale', frame=f)
    # mirror ball hung with a driver from the roof
    sph = bpy.data.meshes.new('MirrorBall_mesh')
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=1.1, calc_uvs=True)
    bm.to_mesh(sph)
    bm.free()
    sph.materials.append(M['mirror'])
    mbo = mk('MS_MirrorBall', sph, C_['ms_fx'], loc=(0, -2, 9.5), parent=rig, tech='UV sphere 64x32, Z location driven by the roof empty (TRANSFORMS variable)',
             why='mirror ball hanging below the roof', app=MATAPP['M_MirrorBall'])
    add_driver(mbo, 'location', 2, 'rz - 5.4', [('rz', 'LOC', roof, 'LOC_Z')])
    # hydraulic lift with Child Of riders (rest pose = frame 1)
    lm = MB().box((0, 0, 0), (6, 4, 0.4)).finish('MS_Lift_mesh')
    lift = mk('MS_Lift_Platform', lm, C_['ms_fx'], loc=(0, -1.5, 1.25), mat=M['steel'], parent=rig, tech='box, Z location keyframed (hydraulic lift)',
              why='lift platform; height at frame %d is the answer' % FRAME_OPEN)
    rest = wmat(lift)
    W['lift'] = lift
    W['lift_rest'] = rest
    for f, z in ((1, 1.25), (60, 5.0), (100, 5.0), (140, 1.25)):
        key_loc(lift, f, 2, z)
    W['ms_riders'] = []
    # curtains (cloth, baked later) + wind
    wind = make_wind('MS_Wind_Field', C_['ms_fx'], (0, 40, 8), 25.0, 1.0)
    W['wind'] = wind
    for nm, x in (('L', -26.5), ('R', 26.5)):
        cm_ = grid_mesh('MS_Curtain_%s_mesh' % nm, 16, 16, 8.0, 8.0, plane='XZ', uv_rect=(0, 0, 2, 2))
        cur = mk('MS_Curtain_%s' % nm, cm_, C_['ms_fx'], loc=(x, 9.5, 9.0), mat=M['curtain'], parent=root,
                 tech='Cloth modifier, pinned top edge, baked cache (frames 1-60)', why='curtain; shape from the baked cloth cache at frame %d' % FRAME_OPEN)
        pin = cur.vertex_groups.new(name='pin')
        zmax = max(v.co.z for v in cm_.vertices)
        pin.add([v.index for v in cm_.vertices if v.co.z > zmax - 1e-3], 1.0, 'REPLACE')
        cl = cur.modifiers.new('Cloth', 'CLOTH')
        cl.settings.vertex_group_mass = 'pin'
        cl.settings.quality = 6
        cl.settings.mass = 0.2
        cl.settings.tension_stiffness = 6
        cl.settings.compression_stiffness = 6
        cl.settings.bending_stiffness = 0.3
        cl.collision_settings.use_collision = False
        cl.point_cache.frame_start = 1
        cl.point_cache.frame_end = 60
        W.setdefault('cloth_objs', []).append(cur)
    log('main stage: %d truss segments, %d fixtures' % (seg_count, fxi))


def add_lift_riders():
    """four dancers on the lift: Child Of constraints, inverse = lift rest matrix"""
    C_ = W['c']
    lift = W['lift']
    rest = W['lift_rest']
    for i in range(4):
        wx = -2.1 + 1.4 * i
        loc_world = Vector((wx, 72.0 - 1.5, 5.0 * 0 + 1.45 + 0.2))
        mm = PEOPLE[(i * 2 + 1) % 6]
        ob = mk('MS_Dancer_%d' % i, mm, C_['ms_fx'], loc=tuple(loc_world), objmat=mat_color('M_Dancer_%d' % i, C(PAL_KEYS[(i * 3) % 12])),
                tech='Child Of constraint to the animated lift (+ object-linked material slot)', why='dancer riding the lift; world position at frame %d is the answer' % FRAME_OPEN)
        con = ob.constraints.new('CHILD_OF')
        con.target = lift
        con.inverse_matrix = rest.inverted()


def build_substage(tag, coll, loc, rotz, mirror, led_mat):
    fr = W['festival_root']
    P = 'SS%s' % tag
    root = emp(P + '_Root', coll, loc=loc, rot=(0, 0, rotz), sc=((-1.0 if mirror else 1.0), 1.0, 1.0), parent=fr, size=2.0, shape='ARROWS',
               tech='empty (sub-stage root%s)' % (', MIRRORED parent with scale X = -1' if mirror else ''))
    dk = MB().box((0, 0, 0.6), (20, 10, 1.2)).finish(P + '_Deck_mesh')
    deck = mk(P + '_Deck', dk, coll, mat=M['stage_floor'], parent=root, tech='box + Bevel modifier', why='sub-stage deck')
    b = deck.modifiers.new('Bevel', 'BEVEL')
    b.width = 0.05
    b.segments = 2
    tr = truss_mesh(2.4, 0.64, 'Truss2_4m_mesh_' + tag)
    tr.materials.append(M['truss'])
    towers = []
    for ti, x in enumerate((-9.6, 9.6)):
        t = emp('%s_Tower_%d' % (P, ti), coll, loc=(x, 3.5, 1.2), parent=root, size=0.8, tech='empty (level 3)')
        for k in range(3):
            mk('%s_Tower_%d_Seg_%d' % (P, ti, k), tr, coll, loc=(0, 0, 1.2 + 2.4 * k), rot=(0, -math.pi / 2, 0), parent=t,
               tech='shared-mesh truss segment (linked duplicate)', why='tower truss')
    beam = emp(P + '_Beam', coll, loc=(0, 3.5, 8.4), parent=root, size=0.8, tech='empty (level 3)')
    segs = []
    for k in range(8):
        segs.append(mk('%s_Beam_Seg_%d' % (P, k), tr, coll, loc=(-8.4 + 2.4 * k, 0, 0), parent=beam,
                       tech='shared-mesh truss segment (linked duplicate)', why='top truss'))
    tags = fixture_meshes(tag)
    for i in range(8):
        build_fixture(100 + (0 if tag == 'A' else 20) + i, coll, segs[i], tags, i % 3)
    # arch tube made from a Bezier curve with bevel (renders as a tube)
    cu = bpy.data.curves.new(P + '_Arch_curve', 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = 0.14
    cu.bevel_resolution = 4
    sp = cu.splines.new('BEZIER')
    sp.bezier_points.add(2)
    for p, co_ in zip(sp.bezier_points, [(-10, -4.7, 1.2), (0, -4.7, 10.5), (10, -4.7, 1.2)]):
        p.co = co_
        p.handle_left_type = p.handle_right_type = 'AUTO'
    cu.materials.append(M['gold'])
    mk(P + '_Arch_Tube', cu, coll, parent=root, tech='Bezier curve with bevel depth (renders as tube)', why='decorative arch', app=MATAPP['M_Gold'])
    # LED backdrop 3x2
    wall = emp(P + '_LED_Wall', coll, loc=(0, 4.8, 1.6), parent=root, size=1.0, tech='empty (LED wall root)')
    for ci in range(3):
        ce = emp('%s_LED_Col_%d' % (P, ci), coll, loc=((ci - 1) * 3.2, 0, 0), parent=wall, tech='empty (LED column)')
        for ri in range(2):
            me = grid_mesh('%s_LED_%d_%d_mesh' % (P, ci, ri), 6, 5, 3.2, 2.6, plane='XZ', uv_rect=(ci / 3, ri / 2, (ci + 1) / 3, (ri + 1) / 2))
            mk('%s_LED_%d_%d' % (P, ci, ri), me, coll, loc=(0, 0, ri * 2.6 + 1.3), parent=ce, mat=led_mat, tech='plane panel with its own UV window', why='LED panel')
    for sx, nm in ((-1, 'L'), (1, 'R')):
        for k in range(3):
            spk_inst('%s_PA_%s_%d' % (P, nm, k), coll, loc=(sx * 11.2, -3.0, 1.2 + 0.23 + 0.46 * k), parent=root)
    rs = MB().box((0, 0, 0.25), (4, 3, 0.5)).finish(P + '_Riser_mesh')
    mk(P + '_Riser', rs, coll, loc=(0, 1.5, 1.2), mat=M['skirt'], parent=root, tech='box', why='riser')
    for i in range(2):
        spk_inst('%s_Amp_%d' % (P, i), coll, loc=(-2.5 + 5 * i, 1.0, 1.2 + 0.2), sc=(0.8, 0.8, 0.8), parent=root)
    return root


def build_substages():
    build_substage('A', W['c']['suba'], (-95, -5, 0), math.radians(40), False, M['led_a'])
    build_substage('B', W['c']['subb'], (95, -5, 0), math.radians(-40), True, M['led_b'])


# ---------------------------------------------------------------- food village: 60 stalls, 5+ level hierarchy, shared meshes with object-linked materials
STALL_NAMES = ['RAMEN', 'TAKOYAKI', 'CREPE', 'CURRY', 'KEBAB', 'TACOS', 'GYOZA', 'LEMONADE', 'COFFEE', 'BURGER', 'YAKISOBA', 'POPCORN',
               'ICE CREAM', 'PIZZA', 'DONUTS', 'SMOOTHIE', 'KARAAGE', 'FRIES', 'BEER', 'TEA', 'MOCHI', 'WAFFLE', 'SATAY', 'PHO',
               'PAELLA', 'FALAFEL', 'SUSHI', 'CHURROS', 'HOTDOG', 'SODA']


def build_village():
    c = W['c']['village']
    fr = W['festival_root']
    vroot = emp('Village_Root', c, loc=(0, -88, 0), parent=fr, size=2.0, shape='ARROWS', tech='empty (level 2)')
    # shared meshes
    mbf = MB()
    for sx in (-1.4, 1.4):
        for sy in (-1.0, 1.0):
            mbf.cyl((sx, sy, 0), (sx, sy, 2.6), 0.05, 8)
    for sy in (-1.0, 1.0):
        mbf.cyl((-1.45, sy, 2.6), (1.45, sy, 2.6), 0.04, 8)
    for sx in (-1.4, 1.4):
        mbf.cyl((sx, -1.0, 2.6), (sx, 1.0, 2.6), 0.04, 8)
    mbf.box((0, 1.0, 1.3), (2.8, 0.05, 2.6))
    frame_m = mbf.finish('Stall_Frame_mesh')
    frame_m.materials.append(M['steel'])
    counter_m = MB().box((0, 0, 0.475), (2.6, 0.8, 0.95)).finish('Stall_Counter_mesh')
    counter_m.materials.append(M['wood1'])

    def sag(X, Y):
        t = (Y + 1.3) / 2.6
        return 2.85 - 0.45 * (1 - t) + 0.05 * np.abs(np.sin(X * 7)) * (1 - t) ** 4 * -1.0
    awning_m = grid_mesh('Stall_Awning_mesh', 24, 12, 3.2, 2.6, zfun=sag, uv_rect=(0, 0, 1, 1))
    awning_m.materials.append(M['tent'])
    menu_m = grid_mesh('Stall_Menu_mesh', 1, 1, 0.9, 0.6, plane='XZ')
    menu_m.materials.append(M['black'])
    cups_m = MB().cyl((0, 0, 0), (0, 0, 0.12), 0.06, 12, r2=0.075).cyl((0, 0, 0.12), (0, 0, 0.24), 0.06, 12, r2=0.075).cyl((0, 0, 0.24), (0, 0, 0.36), 0.06, 12, r2=0.075).finish('Stall_Cups_mesh')
    cups_m.materials.append(mat_color('M_Cups', C('white'), rough=0.4))
    crate_m = MB().box((0, 0, 0.15), (0.5, 0.4, 0.3)).finish('Stall_Crate_mesh')
    crate_m.materials.append(M['wood_proc'])
    grill_m = MB().box((0, 0, 0.1), (0.7, 0.45, 0.2)).cyl((-0.2, 0, 0.2), (0.2, 0, 0.2), 0.12, 14).finish('Stall_Grill_mesh')
    grill_m.materials.append(M['steel'])
    lan_m = MB().sphere((0, 0, 0), 0.13, 12, 8).finish('Stall_Lantern_mesh')
    lan_m.materials.append(M['lantern'])
    n = 0
    for iy in range(6):
        row = emp('Village_Row_%d' % iy, c, loc=(0, -20 + 8 * iy, 0), parent=vroot, size=0.8, tech='empty (level 3)')
        for ix in range(10):
            x = -27 + 6 * ix
            yaw = math.radians(RNG.uniform(-2.5, 2.5))
            st = emp('Stall_%02d' % n, c, loc=(x, 0, 0), rot=(0, 0, yaw), parent=row, size=0.8, shape='CUBE', tech='empty (level 4)')
            fr_ob = mk('Stall_%02d_Frame' % n, frame_m, c, parent=st, tech='shared mesh (linked duplicates), level 5', why='stall frame')
            # counter: object-linked material on a shared mesh (image for some, colour for others)
            if n % 3 == 0:
                cmat = mat_image('M_Counter_%02d' % n, 'counter_wood_0%d_1k' % (1 + (n // 3) % 3), rough=0.7)
            else:
                cmat = mat_color('M_Counter_%02d' % n, shade(C(PAL_KEYS[(n * 7) % 12]), 0.85), rough=0.6)
            ct = mk('Stall_%02d_Counter' % n, counter_m, c, loc=(0, -0.9, 0), parent=st, objmat=cmat,
                    tech='shared mesh + OBJECT-linked material slot', why='counter')
            aw = mk('Stall_%02d_Awning' % n, awning_m, c, parent=fr_ob,
                    objmat=mat_image('M_Awning_%02d' % n, 'awning_%02d_512' % (n % 12 + 1), rough=0.9),
                    tech='shared grid mesh + Solidify modifier + OBJECT-linked material (level 6)', why='awning cloth')
            sm = aw.modifiers.new('Solidify', 'SOLIDIFY')
            sm.thickness = 0.03
            cu = bpy.data.curves.new('Stall_%02d_Text' % n, 'FONT')
            cu.body = '%s %02d' % (STALL_NAMES[n % 30], n + 1)
            cu.size = 0.34
            cu.extrude = 0.02
            cu.align_x = 'CENTER'
            if n % 4 == 0:
                smat = mat_emission('M_SignText_%02d' % n, shade(C(PAL_KEYS[(n * 5 + 2) % 12]), 1.0), 3.0)
            else:
                smat = mat_color('M_SignText_%02d' % n, C(PAL_KEYS[(n * 5 + 2) % 12]), rough=0.5)
            cu.materials.append(smat)
            sg = mk('Stall_%02d_Sign' % n, cu, c, loc=(0, -1.0, 2.38), rot=(math.pi / 2, 0, 0), parent=aw,
                    tech='3D text FONT object (level 7)', why='stall name lettering', app=MATAPP[smat.name])
            mk('Stall_%02d_SignLamp' % n, lan_m, c, loc=(0, 0.1, 0.35), parent=sg, tech='mesh, emission (level 8)', why='sign lamp',
               app=MATAPP['M_LanternWarm'])
            mn = mk('Stall_%02d_Menu' % n, menu_m, c, loc=(0.6, -0.05, 1.5), parent=ct, objmat=mat_image('M_Menu_%d' % (n % 10), 'sign_%02d_512' % (n % 10 + 1), rough=0.6) if True else None,
                    tech='plane with object-linked image material', why='menu board')
            cp = mk('Stall_%02d_Cups' % n, cups_m, c, loc=(-0.8, 0, 0.95), parent=ct, tech='shared mesh', why='cup stack')
            if n % 3 == 1:
                keep_world_parenting(cp)
                META[cp.name]['tech'] += ' (Ctrl+P style parent inverse matrix)'
            mk('Stall_%02d_Crate' % n, crate_m, c, loc=(0.9, 0.05, 0.95), rot=(0, 0, 0.3), parent=ct, tech='shared mesh', why='crate on counter')
            mk('Stall_%02d_Grill' % n, grill_m, c, loc=(0.0, 0.1, 0.95), parent=ct, tech='shared mesh', why='grill')
            mk('Stall_%02d_Lantern' % n, lan_m, c, loc=(1.3, -0.95, 2.4), parent=fr_ob, tech='shared mesh, emission (level 6)', why='hanging lantern',
               app=MATAPP['M_LanternWarm'])
            if n % 3 != 2:
                mk('Stall_%02d_Chef' % n, PEOPLE[n % 6], c, loc=(0.2, 0.25, 0), parent=st, objmat=W['cloth_mats'][n % 14],
                   tech='shared person mesh + OBJECT-linked cloth material', why='stall worker')
            n += 1
    log('village: %d stalls' % n)


# ---------------------------------------------------------------- audience: 640 people, glow sticks, barrier with driven Array, FOH tent
def build_crowd():
    c = W['c']['aud']
    fr = W['festival_root']
    croot = emp('Crowd_Root', c, loc=(0, 0, 0), parent=fr, size=1.0, tech='empty (level 2)')
    stick_m = MB().cyl((0, 0, 0), (0, 0, 0.4), 0.022, 8).finish('GlowStick_mesh')
    stick_mats = [mat_emission('M_GlowStick_%d' % i, C(k), 6.0) for i, k in enumerate(['lime', 'cyan', 'magenta', 'orange', 'yellow', 'pink'])]
    stick_m.materials.append(stick_mats[0])
    n = 0
    sticks = 0
    bx = (-36, -12, 12, 36)
    by = (32, 18)
    for bi_y, cy in enumerate(by):
        for bi_x, cx in enumerate(bx):
            blk = emp('Crowd_Block_%d%d' % (bi_y, bi_x), c, loc=(cx, cy, 0), parent=croot, size=1.0, tech='empty (level 3)')
            group = emp('Crowd_Group_%d%d' % (bi_y, bi_x), c, loc=(0, 0, 0), rot=(0, 0, 0), parent=blk, size=0.5, tech='empty (level 4)')
            for iy in range(8):
                for ix in range(10):
                    v = (n * 7 + ix + iy) % 6
                    px = (ix - 4.5) * 1.08 + RNG.uniform(-0.25, 0.25)
                    py = (iy - 3.5) * 1.08 + RNG.uniform(-0.25, 0.25)
                    rz = math.radians(RNG.uniform(-25, 25)) + math.pi
                    sc = RNG.uniform(0.92, 1.08)
                    cm = W['cloth_mats'][(n * 5 + iy) % 14]
                    p = mk('Person_%03d' % n, PEOPLE[v], c, loc=(px, py, 0), rot=(0, 0, rz), sc=(sc, sc, sc), parent=group, objmat=cm,
                           tech='shared person mesh + OBJECT-linked cloth material (level 5)', why='audience member')
                    if n % 8 == 0:
                        for f, z in ((1, 0.0), (13, 0.22), (25, 0.0), (37, 0.22), (49, 0.0)):
                            p.location.z = z
                            p.keyframe_insert('location', index=2, frame=f)
                        META[p.name]['tech'] += ', jumping: Z keyframed (peak at frame 37)'
                    elif n % 4 == 1:
                        add_driver(p, 'location', 2, 'abs(sin(frame*0.3+%.2f))*0.18' % (n * 0.37))
                        META[p.name]['tech'] += ', jumping: Z driven by expression of the frame'
                    if v in (1, 3, 5) and n % 3 == 0 and sticks < 100:
                        mk('GlowStick_%03d' % sticks, stick_m, c, loc=(0.4, 0, 1.82), rot=(0, 0.35, 0), parent=p,
                           objmat=stick_mats[sticks % 6], tech='emission stick parented to a person (level 6)', why='glow stick held up',
                           app=MATAPP[stick_mats[sticks % 6].name])
                        sticks += 1
                    n += 1
    # front barrier: Array modifier whose count is DRIVEN by a custom property of a controller Empty
    ctrl = emp('Barrier_Ctrl', c, loc=(0, 41, 0), parent=fr, size=1.0, shape='SPHERE', tech='controller Empty with custom property "barrier_count" (drives Array count)')
    ctrl['barrier_count'] = 34
    mb = MB()
    for x in (0.0, 2.5):
        mb.cyl((x, 0, 0), (x, 0, 1.1), 0.04, 8)
    mb.cyl((0, 0, 0.95), (2.5, 0, 0.95), 0.03, 8).cyl((0, 0, 0.15), (2.5, 0, 0.15), 0.03, 8)
    mb.box((1.25, 0, 0.04), (2.5, 0.55, 0.08))
    bar_m = mb.finish('Barrier_mesh')
    bar_m.materials.append(M['barrier'])
    bar = mk('Barrier_Front', bar_m, c, loc=(-42.5, 40.5, 0), parent=fr, tech='Array modifier (count DRIVEN by custom property)',
             why='front-of-stage barrier line, 34 modules')
    ar = bar.modifiers.new('Array', 'ARRAY')
    ar.count = 5
    ar.use_relative_offset = True
    ar.relative_offset_displace = (1.0, 0, 0)
    ar.use_merge_vertices = True
    add_driver(bar, 'modifiers["Array"].count', None, 'n', [('n', 'PROP', ctrl, '["barrier_count"]')])
    chain_m = grid_mesh('BarrierChain_mesh', 1, 1, 2.5, 1.0, plane='XZ', uv_rect=(0, 0, 3, 1))
    chain_m.materials.append(M['chain'])
    ch = mk('Barrier_ChainMesh', chain_m, c, loc=(-41.25, 40.5, 0.6), parent=fr, tech='Array (driven) of a plane with alpha chain-link texture',
            why='chain-link infill (alpha texture)')
    a2 = ch.modifiers.new('Array', 'ARRAY')
    a2.count = 5
    a2.use_relative_offset = True
    a2.relative_offset_displace = (1.0, 0, 0)
    add_driver(ch, 'modifiers["Array"].count', None, 'n', [('n', 'PROP', ctrl, '["barrier_count"]')])
    # FOH tent: pyramid roof with Displace wrinkles + desk
    foh = emp('FOH_Tent', c, loc=(0, 2, 0), parent=fr, size=1.0, tech='empty (level 2)')
    roof_m = MB().cone((0, 0, 3.0), 5.2, 0.0, 2.4, 4, rot=(0, 0, math.pi / 4)).finish('FOH_Roof_mesh')
    roof_m.materials.append(M['tent'])
    roof = mk('FOH_Roof', roof_m, c, parent=foh, tech='pyramid + Subdivision + Displace (wrinkles)', why='FOH tent roof')
    sub = roof.modifiers.new('Subsurf', 'SUBSURF')
    sub.levels = 2
    sub.render_levels = 2
    tx = bpy.data.textures.new('FOH_Wrinkle', 'CLOUDS')
    tx.noise_scale = 1.4
    dp = roof.modifiers.new('Wrinkle', 'DISPLACE')
    dp.texture = tx
    dp.strength = 0.18
    dp.mid_level = 0.5
    posts = MB()
    for sx in (-3.6, 3.6):
        for sy in (-3.6, 3.6):
            posts.cyl((sx, sy, 0), (sx, sy, 3.0), 0.07, 8)
    pm = posts.finish('FOH_Posts_mesh')
    pm.materials.append(M['steel'])
    mk('FOH_Posts', pm, c, parent=foh, tech='cylinders', why='tent posts')
    dm = MB().box((0, 0, 0.55), (3.0, 1.2, 1.1)).box((0, 0, 1.12), (2.2, 0.8, 0.06)).finish('FOH_Desk_mesh')
    dm.materials.append(M['black'])
    mk('FOH_Desk', dm, c, parent=foh, tech='boxes', why='sound desk')
    log('crowd: %d people, %d glow sticks' % (n, sticks))


# ---------------------------------------------------------------- procedural buildings (Geometry Nodes: Extrude Mesh + Mesh Boolean)
def build_gn_buildings():
    c = W['c']['gnb']
    fr = W['festival_root']
    tree = make_building_tree()
    W['gn_building'] = tree
    facades = [mat_image('M_Facade_%02d' % (i + 1), 'facade_%02d_1k' % (i + 1), rough=0.8) for i in range(6)]
    roofs = [mat_image('M_Roof_%02d' % (i + 1), 'roof_tiles_%02d_1k' % (i + 1), rough=0.8) for i in range(2)]
    spec = [('Toilets_West', -82, -36, 0.0, 12, 6, 3.2, 5, 3, 1), ('Toilets_East', 82, -36, math.pi, 12, 6, 3.2, 5, 3, 1),
            ('Medical', 88, -80, -0.4, 9, 7, 3.6, 3, 0, 0), ('Merch_West', -86, -95, 0.3, 14, 8, 5.0, 6, 1, 1),
            ('Merch_East', 62, -104, 0.0, 14, 8, 5.0, 6, 4, 0), ('Ticket_A', -12, -128, 0.0, 6, 4, 3.0, 2, 5, 1),
            ('Ticket_B', 12, -128, 0.0, 6, 4, 3.0, 2, 5, 1), ('Info_Hall', 0, -112, math.pi, 10, 6, 4.4, 4, 2, 0)]
    for nm, x, y, rz, w, d, h, cols, fi, ri in spec:
        me = bpy.data.meshes.new('GNBld_%s_footprint' % nm)
        me.from_pydata([(-w / 2, -d / 2, 0), (w / 2, -d / 2, 0), (w / 2, d / 2, 0), (-w / 2, d / 2, 0)], [], [(0, 1, 2, 3)])
        ob = mk('GNBld_%s' % nm, me, c, loc=(x, y, 0), rot=(0, 0, rz), parent=fr,
                tech='Geometry Nodes building: Extrude Mesh of the footprint face + Mesh Boolean windows/door + roof slab, materials from modifier inputs',
                why='procedural building (the footprint quad itself is not what is drawn)', app=MATAPP[facades[fi].name])
        add_gn(ob, tree, {'Width': float(w), 'Depth': float(d), 'Height': float(h), 'Cols': int(cols),
                          'Wall Material': facades[fi], 'Roof Material': roofs[ri]})
    NOTES.append('GN buildings use Mesh Boolean (EXACT solver). The exact vertex counts of the boolean result differ slightly between Blender 4.2 and 5.2 '
                 '(boolean implementation changed); positions / bounding boxes are identical.')
    log('GN buildings: %d' % len(spec))


def _bezier_curve(name, pts, cyclic=False, bevel=0.0, coll=None, tech='Bezier curve path', why='', export=False, parent=None, z_tilt=False):
    cu = bpy.data.curves.new(name + '_curve', 'CURVE')
    cu.dimensions = '3D'
    cu.bevel_depth = bevel
    sp = cu.splines.new('BEZIER')
    sp.bezier_points.add(len(pts) - 1)
    for p, co_ in zip(sp.bezier_points, pts):
        p.co = co_
        p.handle_left_type = p.handle_right_type = 'AUTO'
    sp.use_cyclic_u = cyclic
    ob = bpy.data.objects.new(name, cu)
    (coll or W['c']['guides']).objects.link(ob)
    if parent is not None:
        ob.parent = parent
    reg(ob, tech, export, why or 'path guide: a curve with no bevel / extrude renders nothing', {'type': 'none'})
    return ob


def build_rides():
    c = W['c']['rides']
    fr = W['festival_root']
    # ---------------- ferris wheel: keyframed hub, gondolas = Child Of (+ Copy Rotation to stay upright)
    root = emp('FW_Root', c, loc=(100, 60, 0), rot=(0, 0, math.radians(20)), parent=fr, size=2.0, shape='ARROWS', tech='empty (level 2, rotated 20 deg)')
    hub_z, R = 17.0, 13.0
    sup = MB()
    for y in (-2.2, 2.2):
        for sx in (-1, 1):
            sup.cyl((sx * 7.0, y, 0), (0, y, hub_z), 0.28, 10)
        sup.cyl((-5.0, y, 2.5), (5.0, y, 2.5), 0.1, 8)
    sup.cyl((0, -2.4, hub_z), (0, 2.4, hub_z), 0.35, 12)
    sm = sup.finish('FW_Support_mesh')
    sm.materials.append(M['steel'])
    mk('FW_Support', sm, c, parent=root, tech='mesh (static)', why='A-frame supports')
    hub = emp('FW_Hub', c, loc=(0, 0, hub_z), parent=root, size=1.5, shape='SPHERE', tech='empty (level 3), rotation Y keyframed (wheel spin)')
    hub_rest = wmat(hub)
    wmb = MB()
    for y in (-1.6, 1.6):
        wmb.torus((0, y, 0), R, 0.18, 64, 8, rot=(math.pi / 2, 0, 0))
        for k in range(24):
            a = 2 * math.pi * k / 24
            wmb.cyl((0, y, 0), (R * math.cos(a), y, R * math.sin(a)), 0.06, 6)
    wmb.cyl((0, -1.6, 0), (0, 1.6, 0), 0.3, 12)
    wm = wmb.finish('FW_Wheel_mesh')
    wm.materials.append(M['white'])
    mk('FW_Wheel', wm, c, parent=hub, tech='mesh: 2 rims (hand-built torus) + 48 spokes, child of the spinning hub (level 4)', why='wheel structure')
    lamp_m = MB().sphere((0, 0, 0), 0.17, 8, 6).finish('FW_Lamp_mesh')
    lamp_mats = [mat_emission('M_FW_Lamp_%d' % i, C(k), 5.0) for i, k in enumerate(['red', 'yellow', 'cyan', 'magenta'])]
    lamp_m.materials.append(lamp_mats[0])
    for k in range(24):
        a = 2 * math.pi * k / 24
        for yi, y in enumerate((-1.6, 1.6)):
            lm = lamp_mats[(k + yi) % 4]
            lp = mk('FW_Lamp_%02d_%d' % (k, yi), lamp_m, c, loc=(R * math.cos(a), y, R * math.sin(a)), parent=hub, objmat=lm,
                    tech='emission lamp on the spinning wheel (level 4), NON-identity parent inverse matrix (Ctrl+P style)', why='wheel lamp', app=MATAPP[lm.name])
            keep_world_parenting(lp)
    gon_m = MB().cyl((0, 0, 0), (0, 0, -0.7), 0.04, 6).box((0, 0, -1.25), (1.5, 1.2, 1.1)).cone((0, 0, -0.62), 0.95, 0.05, 0.5, 8).finish('FW_Gondola_mesh')
    gon_m.materials.append(M['white'])
    for k in range(12):
        a = 2 * math.pi * k / 12 + 0.1
        g = mk('FW_Gondola_%02d' % k, gon_m, c, loc=(R * math.cos(a), 0, hub_z + R * math.sin(a)), parent=root,
               objmat=mat_color('M_Gondola_%02d' % k, C(PAL_KEYS[k % 12]), rough=0.4),
               tech='Child Of constraint to the spinning hub (rest = frame 1) + Copy Rotation (stay upright)',
               why='gondola; position on the circle at frame %d is the answer, cabin stays upright' % FRAME_OPEN)
        co1 = g.constraints.new('CHILD_OF')
        co1.target = hub
        co1.inverse_matrix = hub_rest.inverted()
        co2 = g.constraints.new('COPY_ROTATION')
        co2.target = root
        co2.mix_mode = 'REPLACE'
    for f, v in ((1, 0.0), (241, 2 * math.pi)):
        hub.rotation_euler[1] = v
        hub.keyframe_insert('rotation_euler', index=1, frame=f)
    hub.rotation_euler[1] = 0.0
    make_linear(hub)
    # ---------------- drone on a closed Bezier path (Follow Path, keyed offset)
    path = _bezier_curve('Drone_Path', [(85, 0, 35), (0, 85, 38), (-85, 0, 35), (0, -85, 38)], cyclic=True,
                         tech='Bezier curve (Follow Path target), no bevel: renders nothing', why='flight path guide')
    dm = MB().box((0, 0, 0), (0.55, 0.55, 0.16))
    for sx in (-1, 1):
        for sy in (-1, 1):
            dm.cyl((0, 0, 0), (sx * 0.5, sy * 0.5, 0.05), 0.03, 6)
    drone_m = dm.finish('Drone_mesh')
    drone_m.materials.append(M['fixture'])
    drone = mk('Drone_Cam', drone_m, c, tech='Follow Path constraint (offset factor keyframed, curve follow)',
               why='drone; position on the path at frame %d is the answer' % FRAME_OPEN)
    fp = drone.constraints.new('FOLLOW_PATH')
    fp.target = path
    fp.use_fixed_location = True
    fp.use_curve_follow = True
    fp.forward_axis = 'FORWARD_Y'
    for f, v in ((1, 0.0), (240, 1.0)):
        fp.offset_factor = v
        fp.keyframe_insert('offset_factor', frame=f)
    make_linear(drone)
    prop_m = MB().cyl((0, 0, 0), (0, 0, 0.012), 0.22, 12).finish('Drone_Prop_mesh')
    prop_m.materials.append(M['black'])
    for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
        pr = mk('Drone_Prop_%d' % i, prop_m, c, loc=(sx * 0.5, sy * 0.5, 0.1), parent=drone, tech='mesh, rotation Z keyframed fast (level 2)', why='drone propeller')
        for f, v in ((1, 0.0), (240, 628.0)):
            pr.rotation_euler[2] = v
            pr.keyframe_insert('rotation_euler', index=2, frame=f)
        make_linear(pr)
    # ---------------- parade float (Follow Path on an oval road, keyed offset) with wheels as children
    ppath = _bezier_curve('Parade_Path', [(40, -40, 0.4), (0, -15, 0.4), (-40, -40, 0.4), (0, -65, 0.4)], cyclic=True,
                          tech='Bezier curve (Follow Path target), no bevel: renders nothing', why='parade route guide')
    fmb = MB().box((0, 0, 0.85), (6.0, 2.4, 0.9)).box((-1.2, 0, 2.0), (2.4, 1.8, 1.4)).sphere((1.8, 0, 2.2), 1.2, 24, 16)
    fm = fmb.finish('Parade_Float_mesh')
    fm.materials.append(mat_image('M_ParadeFloat', 'facade_06_1k', rough=0.6))
    flt = mk('Parade_Float', fm, c, tech='Follow Path constraint (offset keyed, curve follow), wheels are children',
             why='parade float; position on the oval at frame %d is the answer' % FRAME_OPEN)
    cf = flt.constraints.new('FOLLOW_PATH')
    cf.target = ppath
    cf.use_fixed_location = True
    cf.use_curve_follow = True
    cf.forward_axis = 'FORWARD_X'
    for f, v in ((1, 0.0), (240, 0.6)):
        cf.offset_factor = v
        cf.keyframe_insert('offset_factor', frame=f)
    make_linear(flt)
    wh_m = MB().cyl((0, -0.15, 0), (0, 0.15, 0), 0.5, 16).finish('Parade_Wheel_mesh')
    wh_m.materials.append(M['rubber'])
    for i, (x, y) in enumerate([(-2.0, -1.25), (-2.0, 1.25), (2.0, -1.25), (2.0, 1.25)]):
        mk('Parade_Wheel_%d' % i, wh_m, c, loc=(x, y, 0.5), parent=flt, tech='mesh, child of the path follower', why='float wheel')
    # ---------------- wind turbines: Shrinkwrap CONSTRAINT drops the root onto the hilly terrain, blades keyed
    tw_m = MB().cyl((0, 0, 0), (0, 0, 30), 1.0, 16, r2=0.55).finish('Turbine_Tower_mesh')
    tw_m.materials.append(M['white'])
    nac_m = MB().box((0, 0, 0), (1.8, 4.6, 1.8)).finish('Turbine_Nacelle_mesh')
    nac_m.materials.append(M['white'])
    hub_m = MB().sphere((0, 0, 0), 0.9, 12, 8).finish('Turbine_Hub_mesh')
    hub_m.materials.append(M['white'])
    bl_m = MB().cone((0, 0, 8.0), 0.55, 0.06, 15.6, 4, rot=(0, 0, math.pi / 4)).finish('Turbine_Blade_mesh')
    bl_m.materials.append(M['white'])
    for i, ang in enumerate((100, 160, 300)):
        a = math.radians(ang)
        tr = emp('Turbine_%d' % i, c, loc=(140 * math.cos(a), 140 * math.sin(a), 60.0), parent=fr, size=2.0, shape='ARROWS',
                 tech='empty with SHRINKWRAP constraint (project -Z onto the terrain)', why='empty: no geometry')
        sc = tr.constraints.new('SHRINKWRAP')
        sc.target = W['terrain']
        sc.shrinkwrap_type = 'PROJECT'
        sc.project_axis = 'NEG_Z'
        sc.project_axis_space = 'WORLD'
        tw = mk('Turbine_%d_Tower' % i, tw_m, c, parent=tr, tech='mesh, child of the shrinkwrapped root (level 3)', why='tower')
        nac = mk('Turbine_%d_Nacelle' % i, nac_m, c, loc=(0, 0, 30.0), parent=tw, tech='mesh (level 4)', why='nacelle')
        hb = emp('Turbine_%d_Hub' % i, c, loc=(0, -2.6, 0), parent=nac, size=1.0, tech='empty (level 5), rotation Y keyframed')
        mk('Turbine_%d_HubCap' % i, hub_m, c, parent=hb, tech='mesh (level 6)', why='rotor hub cap')
        for k in range(3):
            mk('Turbine_%d_Blade_%d' % (i, k), bl_m, c, rot=(0, k * 2 * math.pi / 3, 0), parent=hb, tech='mesh blade, spins with the keyed hub (level 6)',
               why='rotor blade')
        for f, v in ((1, 0.0), (240, 2 * math.pi * 8)):
            hb.rotation_euler[1] = v
            hb.keyframe_insert('rotation_euler', index=1, frame=f)
        hb.rotation_euler[1] = 0.0
        make_linear(hb)
    log('rides built')


def build_extras():
    """alpha-cutout cards (trees, grass, neon) and image-textured props"""
    c = W['c']['terrain']
    fr = W['festival_root']
    # crossed-plane tree billboards (alpha PNG)
    cards = MB()
    tm = bpy.data.meshes.new('TreeCard_mesh')
    bm = bmesh.new()
    for rz in (0.0, math.pi / 2):
        g = grid_mesh('tmp_card', 1, 1, 5.0, 6.0, plane='XZ', uv_rect=(0, 0, 1, 1))
        bm.from_mesh(g)
        bpy.data.meshes.remove(g)
    # rotate the second plane by 90 degrees about Z and lift both so the base touches z=0
    uvl = bm.loops.layers.uv.verify()
    for i, v in enumerate(bm.verts):
        if i >= 4:
            v.co = Vector((-v.co.y, v.co.x, v.co.z))
        v.co.z += 3.0
    bm.to_mesh(tm)
    bm.free()
    cards.bm.free()
    tm.materials.append(M['leaf'])
    for i in range(6):
        a = math.radians(200 + i * 25)
        mk('Tree_Card_%d' % i, tm, c, loc=(118 * math.cos(a), 118 * math.sin(a), 0), rot=(0, 0, i), parent=fr,
           tech='two crossed planes with alpha PNG (cut-out billboard tree)', why='billboard tree, alpha cut-out', app=MATAPP['M_LeafCard'])
    gm = bpy.data.meshes.new('GrassCard_mesh')
    bm = bmesh.new()
    for k in range(2):
        g = grid_mesh('tmp_gc', 1, 1, 1.4, 0.8, plane='XZ', uv_rect=(0, 0, 1, 1))
        bm.from_mesh(g)
        bpy.data.meshes.remove(g)
    for i, v in enumerate(bm.verts):
        if i >= 4:
            v.co = Vector((-v.co.y, v.co.x, v.co.z))
        v.co.z += 0.4
    bm.to_mesh(gm)
    bm.free()
    gmat = mat_alpha_image('M_GrassCard', 'grass_card_512')
    gm.materials.append(gmat)
    for i in range(8):
        mk('Grass_Card_%d' % i, gm, c, loc=(-24 + 7 * i, 58.5, 0), rot=(0, 0, 0.4 * i), parent=fr, tech='crossed planes with alpha PNG (grass tuft cards)',
           why='grass tuft card, alpha cut-out', app=MATAPP['M_GrassCard'])
    nm = grid_mesh('NeonSign_mesh', 1, 1, 4.0, 2.5, plane='XZ')
    nm.materials.append(M['neon'])
    for i, (x, z) in enumerate([(-14, 4.6), (14, 4.6), (0, 7.8)]):
        mk('Neon_Sign_%d' % i, nm, c, loc=(x, -126.6, z), parent=fr, tech='plane with alpha PNG (neon outline)', why='neon sign, alpha cut-out',
           app=MATAPP['M_NeonSign'])
    crate = MB().box((0, 0, 0.25), (0.5, 0.5, 0.5)).finish('PropCrate_mesh')
    for i in range(8):
        pe = '.tga' if i >= 6 else ''
        mm = mat_image('M_Prop_%02d' % (i + 1), 'prop_%02d_256' % (i + 1), rough=0.7)
        mk('Prop_Crate_%d' % (i + 1), crate, c, loc=(-10 + 2.8 * i, -41, 0), rot=(0, 0, 0.25 * i), parent=fr, objmat=mm,
           tech='shared box mesh + OBJECT-linked image material (png/tga/bmp variety)', why='prop crate')
    log('extras built')


def tube_mesh(name, r, h, nseg, nrings, axis='Z'):
    th = np.linspace(0, 2 * math.pi, nseg, endpoint=False, dtype=np.float32)
    zz = np.linspace(0, h, nrings + 1, dtype=np.float32)
    T, Zm = np.meshgrid(th, zz)
    a, b, c_ = r * np.cos(T), r * np.sin(T), Zm
    co = np.stack([a.ravel(), b.ravel(), c_.ravel()], axis=1) if axis == 'Z' else np.stack([c_.ravel(), a.ravel(), b.ravel()], axis=1)
    idx = np.arange(nseg * (nrings + 1)).reshape(nrings + 1, nseg)
    f = np.stack([idx[:-1].ravel(), np.roll(idx[:-1], -1, axis=1).ravel(), np.roll(idx[1:], -1, axis=1).ravel(), idx[1:].ravel()], axis=1)
    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], f.tolist())
    uvl = me.uv_layers.new(name='UVMap')
    U = (T / (2 * math.pi)).ravel()
    V = (Zm / max(h, 1e-6)).ravel()
    uvl.data.foreach_set('uv', np.stack([U[f.ravel()], V[f.ravel()]], axis=1).astype(np.float32).ravel())
    return me


def _strip_mesh(name, L, kind, mats):
    """kind 'bunting': hanging triangles along +X (z=0 top edge); 'cable': thin tube along +X"""
    if kind == 'cable':
        me = tube_mesh(name, 0.03, L, 6, max(8, int(L / 0.8)), axis='X')
        me.materials.append(mats[0])
        return me
    n = max(4, int(L / 0.6))
    step = L / n
    vs, fs, ms = [], [], []
    for i in range(n):
        x0 = i * step + 0.04
        x1 = (i + 1) * step - 0.04
        base = len(vs)
        vs += [(x0, 0, 0), (x1, 0, 0), ((x0 + x1) / 2, 0, -0.55)]
        fs.append((base, base + 1, base + 2))
        ms.append(i % len(mats))
    # thin rope along the top so the strip stays connected for the Curve modifier
    base = len(vs)
    vs += [(0, 0, 0.01), (L, 0, 0.01), (L, 0, -0.01), (0, 0, -0.01)]
    fs.append((base, base + 1, base + 2, base + 3))
    ms.append(0)
    me = bpy.data.meshes.new(name)
    me.from_pydata(vs, [], fs)
    uvl = me.uv_layers.new(name='UVMap')
    uv = []
    for f in fs:
        if len(f) == 3:
            uv += [(0, 0), (1, 0), (0.5, 1)]
        else:
            uv += [(0, 0), (1, 0), (1, 1), (0, 1)]
    uvl.data.foreach_set('uv', np.asarray(uv, np.float32).ravel())
    for m in mats:
        me.materials.append(m)
    for p, mi in zip(me.polygons, ms):
        p.material_index = mi
    return me


def _line_item(name, p0, p1, sag, kind, mats, coll, tech, why):
    p0, p1 = Vector(p0), Vector(p1)
    mid = (p0 + p1) / 2 - Vector((0, 0, sag))
    cu = _bezier_curve(name + '_Guide', [tuple(p0), tuple(mid), tuple(p1)], coll=W['c']['guides'],
                       tech='Bezier curve (Curve modifier target), no bevel: renders nothing', why='guide for the deformed %s' % name)
    L = (p1 - p0).length * 1.03 + sag * 0.5
    me = _strip_mesh(name + '_mesh', L, kind, mats)
    ob = mk(name, me, coll, parent=None, tech=tech, why=why)
    cm = ob.modifiers.new('CurveDeform', 'CURVE')
    cm.object = cu
    cm.deform_axis = 'POS_X'
    return ob, cu


def _cloth_setup(ob, pin_ids, frames=60, soft=False):
    pin = ob.vertex_groups.new(name='pin')
    pin.add(pin_ids, 1.0, 'REPLACE')
    cl = ob.modifiers.new('Cloth', 'CLOTH')
    cl.settings.vertex_group_mass = 'pin'
    cl.settings.quality = 5
    if soft:
        cl.settings.mass = 0.15
        cl.settings.tension_stiffness = 4
        cl.settings.compression_stiffness = 4
        cl.settings.shear_stiffness = 4
        cl.settings.bending_stiffness = 0.05
    cl.collision_settings.use_collision = False
    cl.point_cache.frame_start = 1
    cl.point_cache.frame_end = frames
    W.setdefault('cloth_objs', []).append(ob)


def build_decor():
    c = W['c']['decor']
    fr = W['festival_root']
    # ---------------- cloth flags on poles (baked cloth, wind)
    pole_m = MB().cyl((0, 0, 0), (0, 0, 9.0), 0.07, 10).sphere((0, 0, 9.1), 0.1, 8, 6).finish('FlagPole_mesh')
    pole_m.materials.append(M['steel'])
    for k in range(14):
        th = math.radians(-160 + 10 * k)
        x, y = 112 * math.cos(th), 112 * math.sin(th)
        pole = mk('Flag_Pole_%02d' % k, pole_m, c, loc=(x, y, 0), parent=fr, tech='mesh (shared)', why='flag pole')
        fm = grid_mesh('Flag_%02d_mesh' % k, 20, 12, 3.0, 1.8, plane='XZ')
        fl = mk('Flag_%02d' % k, fm, c, loc=(x + 1.58, y, 7.9), parent=None,
                objmat=mat_image('M_Flag_%02d' % k, 'flag_%02d_512' % (k % 10 + 1), rough=0.9),
                tech='Cloth modifier (left edge pinned to the pole), baked cache frames 1-60, wind force field',
                why='flag; shape at frame %d comes from the baked cloth cache' % FRAME_OPEN)
        xmin = min(v.co.x for v in fm.vertices)
        _cloth_setup(fl, [v.index for v in fm.vertices if v.co.x < xmin + 1e-3], soft=True)
    # ---------------- VIP tent canopies: cloth pinned at the 4 corners (sag), posts
    post_m = MB().cyl((0, 0, 0), (0, 0, 3.5), 0.08, 10).finish('TentPost_mesh')
    post_m.materials.append(M['steel'])
    for k, (x, y) in enumerate([(-62, 8), (62, 8), (-62, -30), (62, -30)]):
        cm_ = grid_mesh('VIPTent_%d_mesh' % k, 28, 28, 8.0, 8.0)
        cv = mk('VIP_Canopy_%d' % k, cm_, c, loc=(x, y, 3.5), objmat=mat_image('M_VIPCanopy_%d' % k, 'tent_canvas_2k', rough=0.95),
                tech='Cloth modifier pinned at 4 corners, baked cache frames 1-60', why='canopy that sags between posts; shape from the baked cloth at frame %d' % FRAME_OPEN)
        ids = [v.index for v in cm_.vertices if abs(v.co.x) > 3.3 and abs(v.co.y) > 3.3]
        _cloth_setup(cv, ids)
        for sx in (-4, 4):
            for sy in (-4, 4):
                mk('VIP_Post_%d_%d%d' % (k, sx > 0, sy > 0), post_m, c, loc=(x + sx, y + sy, 0), parent=fr, tech='mesh (shared)', why='canopy post')
    # ---------------- pyramid tents: Subdivision + Displace
    for k, (x, y) in enumerate([(-46, -96), (46, -96), (-64, -58), (64, -58)]):
        pm = MB().cone((0, 0, 1.6), 3.6, 0.0, 3.2, 4, rot=(0, 0, math.pi / 4)).box((0, 0, 0.05), (5.0, 5.0, 0.1)).finish('PyramidTent_%d_mesh' % k)
        pm.materials.append(M['tent'])
        pt = mk('Pyramid_Tent_%d' % k, pm, c, loc=(x, y, 0), parent=fr, tech='mesh + Subdivision + Displace (cloud texture)', why='wrinkled tent')
        sb = pt.modifiers.new('Subsurf', 'SUBSURF')
        sb.levels = 2
        sb.render_levels = 2
        tx = bpy.data.textures.new('PyrWrinkle_%d' % k, 'CLOUDS')
        tx.noise_scale = 1.1
        dp = pt.modifiers.new('Wrinkle', 'DISPLACE')
        dp.texture = tx
        dp.strength = 0.2
        dp.mid_level = 0.5
    # ---------------- bunting (Curve deform) + poles
    bp_m = MB().cyl((0, 0, 0), (0, 0, 6.2), 0.06, 8).finish('BuntingPole_mesh')
    bp_m.materials.append(M['steel'])
    bmats = [mat_color('M_Bunting_%d' % i, C(k), rough=0.8) for i, k in enumerate(['red', 'yellow', 'blue', 'green'])]
    lines = [((-34, -60, 5.8), (-6, -60, 5.8)), ((6, -60, 5.8), (34, -60, 5.8)), ((-34, -22, 5.8), (-34, -48, 5.8)),
             ((34, -22, 5.8), (34, -48, 5.8)), ((-20, 46, 5.4), (20, 46, 5.4)), ((-60, 20, 5.4), (-60, 48, 5.4)),
             ((60, 20, 5.4), (60, 48, 5.4)), ((-18, -100, 5.8), (18, -100, 5.8))]
    for k, (p0, p1) in enumerate(lines):
        for j, p in enumerate((p0, p1)):
            mk('Bunting_Pole_%d_%d' % (k, j), bp_m, c, loc=(p[0], p[1], 0), parent=fr, tech='mesh (shared)', why='bunting pole')
        _line_item('Bunting_%d' % k, p0, p1, 1.5, 'bunting', bmats, c,
                   'mesh strip of triangles + Curve (deform) modifier following a Bezier guide; 4 materials by face index',
                   'bunting line sagging between poles; deformed shape is the answer')
    # ---------------- festoon cables (Curve deform on a thin tube)
    cmats = [M['wire']]
    for k, (p0, p1) in enumerate([((-19.5, 63, 14.9), (19.5, 63, 14.9)), ((-19.5, 81, 14.9), (19.5, 81, 14.9)), ((-70, -75, 6.0), (-40, -75, 6.0)),
                                  ((40, -75, 6.0), (70, -75, 6.0)), ((-10, -20, 6.0), (10, -20, 6.0)), ((-25, 36, 7.0), (25, 36, 7.0))]):
        _line_item('Cable_Swag_%d' % k, p0, p1, 1.0, 'cable', cmats, c, 'thin tube + Curve (deform) modifier following a Bezier guide',
                   'cable hanging in a catenary-like curve')
    # ---------------- fence made by Array(fit curve) + Curve deform
    guide = _bezier_curve('Fence_Guide', [(-40, -56, 0.0), (-12, -48, 0.0), (14, -62, 0.0), (42, -52, 0.0)], coll=W['c']['guides'],
                          tech='Bezier curve (Array fit-curve + Curve modifier target), no bevel: renders nothing', why='fence path guide')
    fm_ = MB().cyl((0, 0, 0), (0, 0, 1.2), 0.05, 6).cyl((0, 0, 1.0), (2.0, 0, 1.0), 0.03, 6).cyl((0, 0, 0.5), (2.0, 0, 0.5), 0.03, 6).finish('FenceModule_mesh')
    fm_.materials.append(M['wood_proc'])
    fence = mk('Fence_Along_Path', fm_, c, tech='Array modifier (Fit Curve) + Curve (deform) modifier on a Bezier guide',
               why='fence module repeated along and bent to the guide curve')
    ar = fence.modifiers.new('Array', 'ARRAY')
    ar.fit_type = 'FIT_CURVE'
    ar.curve = guide
    ar.use_relative_offset = True
    ar.relative_offset_displace = (1.0, 0, 0)
    cd = fence.modifiers.new('Bend', 'CURVE')
    cd.object = guide
    cd.deform_axis = 'POS_X'
    # ---------------- street banners with animated shape keys
    sp_m = MB().cyl((0, 0, 0), (0, 0, 4.2), 0.05, 8).finish('BannerPole_mesh')
    sp_m.materials.append(M['steel'])
    for k in range(8):
        x = -66 + 19 * k if k < 7 else 70
        y = -78
        pl = mk('Banner_Pole_%d' % k, sp_m, c, loc=(x, y, 0), parent=fr, tech='mesh (shared)', why='banner pole')
        gm = grid_mesh('Banner_%d_mesh' % k, 6, 16, 0.9, 2.4, plane='XZ')
        b = mk('Banner_%d' % k, gm, c, loc=(0.5, 0, 1.0), parent=pl, objmat=mat_image('M_StreetBanner_%d' % k, 'flag_%02d_512' % ((k * 3) % 10 + 1), rough=0.8),
               tech='grid with shape keys (Basis + Wave), Wave value keyframed', why='street banner; shape at frame %d (value of key Wave) is the answer' % FRAME_OPEN)
        b.shape_key_add(name='Basis')
        sk = b.shape_key_add(name='Wave')
        for i, v in enumerate(gm.vertices):
            sk.data[i].co = (v.co.x, v.co.y + 0.18 * math.sin(v.co.z * 2.6 + k) * (v.co.z + 1.2) / 2.4, v.co.z)
        for f, val in ((1, 0.0), (20, 1.0), (40, 0.0), (60, 1.0)):
            sk.value = val
            sk.keyframe_insert('value', frame=f)
        sk.value = 0.0
    # ---------------- balloons: location driven by expressions, tether strings: Copy Location constraint
    bal_m = MB().sphere((0, 0, 0), 0.55, 16, 10, (1, 1, 1.2)).finish('Balloon_mesh')
    str_m = MB().cyl((0, 0, 0), (0, 0, -6.0), 0.012, 6).finish('BalloonString_mesh')
    str_m.materials.append(M['white'])
    for k in range(15):
        x = -28 + 4.0 * k
        y = -38 + 4.0 * math.sin(k * 0.9)
        bm = mat_color('M_Balloon_%02d' % k, C(PAL_KEYS[(k * 5) % 12]), rough=0.2)
        bl = mk('Balloon_%02d' % k, bal_m, c, loc=(x, y, 8.0), parent=fr, objmat=bm, tech='mesh; Z location driven by sin(frame) expression', why='balloon; height at frame %d is the answer' % FRAME_OPEN)
        add_driver(bl, 'location', 2, '8.0 + 0.9*sin(frame*0.11+%.2f)' % (k * 0.8))
        st = mk('Balloon_String_%02d' % k, str_m, c, loc=(0, 0, -0.66), tech='Copy Location constraint (offset) following the balloon',
                why='tether; hangs from the balloon, position at frame %d is the answer' % FRAME_OPEN)
        cc = st.constraints.new('COPY_LOCATION')
        cc.target = bl
        cc.use_offset = True
    # ---------------- Lattice-twisted tower
    tw = tube_mesh('TwistTower_mesh', 0.8, 8.0, 20, 24)
    tw.materials.append(mat_image('M_TwistTower', 'awning_07_512', rough=0.5))
    tower = mk('Twist_Tower', tw, c, loc=(55, -45, 0), parent=fr, tech='mesh + Lattice modifier (twisted)', why='twisted tower; deformed shape is the answer')
    lat = bpy.data.lattices.new('TwistLattice')
    lat.points_u, lat.points_v, lat.points_w = 2, 2, 6
    lo = bpy.data.objects.new('Twist_Lattice', lat)
    c.objects.link(lo)
    lo.location = (55, -45, 4.05)
    lo.scale = (2.2, 2.2, 8.4)
    lo.parent = fr
    reg(lo, 'Lattice object (deformer for Twist_Tower)', False, 'lattice is not geometry: it is only a deformer', {'type': 'none'})
    for p in lat.points:
        ang = (p.co[2] + 0.5) * 1.8
        x0, y0 = p.co[0], p.co[1]
        p.co_deform[0] = x0 * math.cos(ang) - y0 * math.sin(ang)
        p.co_deform[1] = x0 * math.sin(ang) + y0 * math.cos(ang)
        p.co_deform[2] = p.co[2]
    lm = tower.modifiers.new('Lattice', 'LATTICE')
    lm.object = lo
    # ---------------- Screw modifier spiral stair
    sm = bpy.data.meshes.new('SpiralStair_mesh')
    sm.from_pydata([(1.0, 0, 0), (2.6, 0, 0)], [(0, 1)], [])
    sm.materials.append(mat_image('M_SpiralStair', 'awning_02_512', rough=0.6))
    ss = mk('Spiral_Stair', sm, c, loc=(-55, -45, 0), parent=fr, tech='2-vertex edge + Screw modifier (720 deg, 64 steps)', why='helical ramp made by the Screw modifier')
    sc = ss.modifiers.new('Screw', 'SCREW')
    sc.angle = math.radians(720)
    sc.steps = 64
    sc.render_steps = 64
    sc.screw_offset = 6.0
    sc.axis = 'Z'
    # ---------------- entrance gate: half mesh + Mirror modifier with a mirror object
    gc = emp('Gate_Center', c, loc=(0, -128, 0), parent=fr, size=1.0, tech='Empty used as the mirror object of Gate_Half')
    gm_ = MB().box((3.0, 0, 3.0), (1.0, 1.0, 6.0)).box((1.6, 0, 6.3), (3.4, 0.9, 0.7)).box((3.0, 0, 6.9), (1.2, 1.1, 0.5)).finish('GateHalf_mesh')
    gm_.materials.append(M['brick'])
    gate = mk('Gate_Half', gm_, c, loc=(0, -128, 0), parent=fr, tech='half mesh + Mirror modifier (mirror object, merge)', why='entrance gate, the other half only exists through the modifier')
    mm = gate.modifiers.new('Mirror', 'MIRROR')
    mm.use_axis[0] = True
    mm.mirror_object = gc
    mm.use_mirror_merge = True
    # ---------------- Geometry-nodes instancers (one realized, one left as instances)
    t_inst = make_lantern_tree(False)
    t_real = make_lantern_tree(True)
    pt = bpy.data.meshes.new('GarlandBase_mesh')
    pt.from_pydata([(0, 0, 0)], [], [])
    g1 = mk('Lantern_Garland_Instanced', pt, c, loc=(-34, -62, 4.4), parent=fr, tech='Geometry Nodes: Mesh Line > Instance on Points (Object Info), left as INSTANCES',
            why='garland of lanterns (14 instances of a hidden source object)', app=MATAPP['M_LanternWarm'], inst_leaf=14)
    add_gn(g1, t_inst, {'Count': 14, 'Spacing': 5.0, 'Lantern': W['lantern_src']})
    pt2 = bpy.data.meshes.new('GarlandBase2_mesh')
    pt2.from_pydata([(0, 0, 0)], [], [])
    g2 = mk('Lantern_Garland_Realized', pt2, c, loc=(-30, -120, 4.0), parent=fr, tech='Geometry Nodes: Instance on Points then Realize Instances (real mesh)',
            why='garland of lanterns (12, realized into one mesh)', app=MATAPP['M_LanternWarm'])
    add_gn(g2, t_real, {'Count': 12, 'Spacing': 5.4, 'Lantern': W['lantern_src']})
    # ---------------- NURBS surface canopy (operator; skipped if unavailable)
    try:
        n0 = set(bpy.data.objects.keys())
        bpy.ops.surface.primitive_nurbs_surface_surface_add(radius=4.0, location=(-100, 40, 6.0))
        so = [o for o in bpy.data.objects if o.name not in n0][0]
        for cc in list(so.users_collection):
            cc.objects.unlink(so)
        c.objects.link(so)
        so.name = 'Canopy_NURBS'
        so.parent = fr
        sp = so.data.splines[0]
        for p in sp.points:
            p.co.z += 2.2 * math.cos(p.co.x * 0.4) * math.cos(p.co.y * 0.4)
        so.data.materials.append(M['glass'])
        reg(so, 'NURBS SURFACE object', True, 'curved glass canopy (surface object)', MATAPP['M_GlassPane'])
    except Exception as e:
        NOTES.append('NURBS surface could not be created in this Blender (%s); left out.' % e)
    log('decor built')


# ---------------------------------------------------------------- objects that must NOT be exported (many different reasons) + other scenes + cameras
def build_hidden_states():
    C_ = W['c']
    fr = W['festival_root']
    vl = W['vl_final']
    # 1. X_Construction: collection hidden by the EYE icon in view layer "Final" (visible in "Layout")
    pole_m = MB().cyl((0, 0, 0), (0, 0, 6.0), 0.05, 8).finish('ScaffoldPole_mesh')
    pole_m.materials.append(M['steel'])
    for i in range(18):
        mk('Scaffold_Pole_%02d' % i, pole_m, C_['constr'], loc=(-24 + 2.8 * (i % 9), 90 + 3 * (i // 9), 0), parent=None, export=False,
           tech='mesh in a collection hidden by the eye icon (view layer Final)',
           why='collection X_Construction is hidden with the EYE icon in the opened view layer Final (visible in Layout)')
    # 2. X_Rehearsal_Only: collection EXCLUDED in view layer "Final"
    for i in range(14):
        mk('Rehearsal_Band_%02d' % i, PEOPLE[i % 6], C_['rehearsal'], loc=(-8 + 1.3 * i, 70 + (i % 3), 1.7), objmat=W['cloth_mats'][i % 14], export=False,
           tech='mesh in a collection EXCLUDED from view layer Final', why='collection X_Rehearsal_Only is excluded in the opened view layer Final (only in Layout)')
    # 3. X_NoRender: collection camera icon off
    for i in range(6):
        mk('RefHuman_%d' % i, PEOPLE[i], C_['norender'], loc=(-30 + 1.5 * i, 10, 0), export=False, tech='mesh in a collection with the camera icon off',
           why='collection X_NoRender has the camera icon (hide_render) off: scale-reference figures never render')
    # 4. X_Collision_Proxy: collection monitor icon off
    for i in range(6):
        pm = MB().box((0, 0, 1.0), (4.0 + i, 3.0, 2.0)).finish('Proxy_mesh_%d' % i)
        mk('Proxy_Box_%d' % i, pm, C_['proxy'], loc=(-50 + 20 * i, 60, 0), export=False, tech='collision proxy box in a collection with the monitor icon off',
           why='collection X_Collision_Proxy has the monitor icon (hide_viewport) off')
    # 5. individually hidden objects inside visible collections
    bar_m = MB().box((0, 0, 0.5), (2.5, 0.3, 1.0)).finish('OldBarrier_mesh')
    bar_m.materials.append(M['barrier'])
    for i in range(8):
        o = mk('Old_Barrier_%d' % i, bar_m, C_['aud'], loc=(-20 + 5 * i, 44, 0), export=False, tech='mesh hidden with the EYE icon in view layer Final',
               why='hidden with the eye icon (Hide in Viewport) in the opened view layer Final')
        o.hide_set(True, view_layer=vl)
    stack_m = MB().box((0, 0, 0.5), (1.0, 1.0, 1.0)).finish('HiddenStack_mesh')
    stack_m.materials.append(M['wood_proc'])
    for i in range(6):
        o = mk('Stack_Disabled_%d' % i, stack_m, C_['aud'], loc=(-20 + 3 * i, 48, 0), export=False, tech='mesh with the object monitor icon off (hide_viewport)',
               why='Disable in Viewports (monitor icon) is on')
        o.hide_viewport = True
    for i in range(6):
        gm = MB().box((0, 0, 1.0), (2.0, 2.0, 2.0)).finish('GuideMesh_mesh_%d' % i)
        gm.materials.append(M['glass'])
        o = mk('Guide_Volume_%d' % i, gm, C_['ms_fx'], loc=(-15 + 6 * i, 62, 0), parent=None, export=False, tech='mesh with the camera icon off (hide_render)',
               why='Disable in Renders (camera icon) is on: visible in the viewport only')
        o.hide_render = True
    # 6. ray visibility
    bl = grid_mesh('ShadowBlocker_mesh', 1, 1, 6.0, 6.0)
    bl.materials.append(M['black'])
    for i in range(4):
        o = mk('Shadow_Blocker_%d' % i, bl, C_['ms_fx'], loc=(-18 + 12 * i, 66, 12.5), export=False,
               tech='plane with Ray Visibility > Camera off', why='Ray Visibility: Camera is off, so it is invisible to the camera (only casts shadows)')
        o.visible_camera = False
    ns = MB().box((0, 0, 0.4), (0.8, 0.8, 0.8)).finish('NoShadowProp_mesh')
    ns.materials.append(M['wood_proc'])
    for i in range(2):
        o = mk('Prop_NoShadow_%d' % i, ns, C_['aud'], loc=(-6 + 12 * i, -2, 0), export=True, tech='mesh with Ray Visibility > Shadow off (camera still sees it)',
               why='only the shadow ray visibility is off: still visible and rendered')
        o.visible_shadow = False
    # 7. objects linked into TWO collections (one hidden, one visible) and into excluded + visible
    cr = MB().box((0, 0, 0.3), (0.6, 0.6, 0.6)).finish('SharedCrate_mesh')
    cr.materials.append(M['wood_proc'])
    for i in range(4):
        o = mk('Shared_Crate_%d' % i, cr, C_['aud'], loc=(8 + 1.5 * i, -2, 0), export=True, tech='object linked into a visible AND an eye-hidden collection',
               why='in two collections: X_Construction (hidden) and 05_AudienceArea (visible), so it is shown')
        link_also(o, C_['constr'])
    for i in range(2):
        o = mk('Shared_Cone_%d' % i, MB().cone((0, 0, 0.4), 0.3, 0.02, 0.8, 12).finish('SharedCone_mesh_%d' % i), C_['aud'], loc=(-8 - 1.5 * i, -2, 0), mat=M['flame'],
               export=True, tech='object linked into a visible AND an excluded collection', why='also linked to SRC_Instances (excluded) but 05_AudienceArea is visible',
               app=MATAPP['M_Flame'])
        link_also(o, C_['src'])
    # hidden collection-instance Empties (the instances vanish with them)
    e1 = spk_inst('Spare_Speaker_Eye', C_['aud'], loc=(-14, -4, 0.3))
    META[e1.name].update(export=False, why='collection-instance Empty hidden with the eye icon in view layer Final (its instances disappear with it)')
    e1.hide_set(True, view_layer=vl)
    e2 = spk_inst('Spare_Speaker_NoRender', C_['aud'], loc=(-16, -4, 0.3))
    META[e2.name].update(export=False, why='collection-instance Empty with the camera icon (hide_render) on: instances are not rendered')
    e2.hide_render = True
    NOTES.append('Visibility states used: eye icon on an object / on a collection (per view layer), monitor icon on an object / collection, camera icon on an object / '
                 'collection, collection exclude (checkbox) differing between view layers Final and Layout, Ray Visibility camera off (false) vs shadow off (true), '
                 'objects linked into two collections (true when any collection is visible), instance-source collections that are excluded or in no scene.')
    log('hidden-state objects built')


def build_other_scenes():
    C_ = W['c']
    cs = bpy.data.scenes.new('Concept_Sketch')
    cc = bpy.data.collections.new('Concept_Objs')
    cs.collection.children.link(cc)
    for i in range(12):
        me = MB().box((0, 0, 1), (3 + i % 3, 3, 2 + i % 4)).finish('Concept_Box_mesh_%d' % i)
        me.materials.append(M['concrete'])
        mk('Concept_Box_%02d' % i, me, cc, loc=(-20 + 4 * i, 0, 0), export=False, tech='mesh only in scene Concept_Sketch',
           why='belongs to the other scene Concept_Sketch, not to the opened scene Festival')
    cs.collection.children.link(C_['gnb'])          # shared collection: the GN buildings are in both scenes
    rs = bpy.data.scenes.new('Rehearsal_Room')
    rc = bpy.data.collections.new('Rehearsal_Objs')
    rs.collection.children.link(rc)
    for i in range(10):
        mk('RehearsalRoom_Person_%02d' % i, PEOPLE[i % 6], rc, loc=(i * 1.2, 0, 0), objmat=W['cloth_mats'][i], export=False,
           tech='mesh only in scene Rehearsal_Room', why='belongs to the other scene Rehearsal_Room')
    NOTES.append('Scenes: Festival (opened), Concept_Sketch (12 own objects + the 06_Buildings_GN collection shared with Festival), Rehearsal_Room (10 own objects).')


def build_camera_lights():
    c = W['c']['lights']
    scn = W['scn']
    sd = bpy.data.lights.new('Sun_Main', 'SUN')
    sd.energy = 2.5
    so = bpy.data.objects.new('Sun_Main', sd)
    c.objects.link(so)
    so.rotation_euler = (math.radians(55), math.radians(10), math.radians(35))
    reg(so, 'sun light', False, 'lights are not exported as geometry', {'type': 'none'})

    def cam(name, loc, target, lens):
        cd = bpy.data.cameras.new(name)
        cd.lens = lens
        cd.clip_end = 1500.0
        co = bpy.data.objects.new(name, cd)
        c.objects.link(co)
        co.location = loc
        co.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
        reg(co, 'camera', False, 'cameras are not exported as geometry', {'type': 'none'})
        return co
    a = cam('Cam_Aerial', (75, -150, 62), (5, 18, 6), 27)
    cam('Cam_Audience', (0, 4, 4.5), (0, 72, 8), 22)
    scn.camera = a
    try:
        scn.view_settings.view_transform = 'Standard'
    except Exception:
        pass
    scn.render.resolution_x = 1920
    scn.render.resolution_y = 1080
    w = bpy.data.worlds.new('FestivalSky')
    if w.node_tree is None and hasattr(w, 'use_nodes'):
        w.use_nodes = True
    try:
        nt = w.node_tree
        bg = nt.nodes.get('Background')
        sky = nt.nodes.new('ShaderNodeTexSky')
        nt.links.new(sky.outputs['Color'], bg.inputs['Color'])
        bg.inputs['Strength'].default_value = 0.12
    except Exception:
        try:
            w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.45, 0.6, 0.85, 1.0)
        except Exception:
            pass
    scn.world = w


# ==== MEASURE-BEGIN  (shared with verify_festival.py: measures the *evaluated* scene of the file that is open)
from contextlib import contextmanager

GEOM_TYPES = ('MESH', 'CURVE', 'FONT', 'SURFACE', 'CURVES', 'META', 'POINTCLOUD', 'VOLUME', 'GPENCIL', 'GREASEPENCIL')


def _window():
    return bpy.context.window_manager.windows[0]


@contextmanager
def all_visible(scene, vl):
    """temporarily un-hide / un-exclude everything so that every object of the scene is evaluated, restored afterwards"""
    saved_lc, saved_col, saved_ob = [], [], []

    def walk(lc):
        saved_lc.append((lc, lc.exclude, lc.hide_viewport))
        saved_col.append((lc.collection, lc.collection.hide_viewport))
        for ch in lc.children:
            walk(ch)
    walk(vl.layer_collection)

    def open_(lc):
        lc.exclude = False
        lc.hide_viewport = False
        lc.collection.hide_viewport = False
        for ch in lc.children:
            open_(ch)
    open_(vl.layer_collection)
    for ob in scene.objects:
        saved_ob.append((ob, ob.hide_viewport, ob.hide_get(view_layer=vl)))
        ob.hide_viewport = False
        ob.hide_set(False, view_layer=vl)
    try:
        yield
    finally:
        for ob, hv, hg in saved_ob:
            ob.hide_set(hg, view_layer=vl)
            ob.hide_viewport = hv
        for col, hv in saved_col:
            col.hide_viewport = hv
        for lc, ex, hv in saved_lc:
            lc.hide_viewport = hv
        for lc, ex, hv in saved_lc:
            lc.exclude = ex


def _bbox_world(ob, mat):
    cs = [mat @ Vector(c) for c in ob.bound_box]
    mn = [min(c[i] for c in cs) for i in range(3)]
    mx = [max(c[i] for c in cs) for i in range(3)]
    return mn, mx


def _union(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return [min(a[0][i], b[0][i]) for i in range(3)], [max(a[1][i], b[1][i]) for i in range(3)]


def _eval_counts(oe):
    """(vertices, faces) of the evaluated object"""
    t = oe.type
    if t == 'MESH':
        m = oe.data
        return len(m.vertices), len(m.polygons)
    if t in ('CURVE', 'FONT', 'SURFACE', 'META'):
        try:
            m = oe.to_mesh()
            r = (len(m.vertices), len(m.polygons))
            oe.to_mesh_clear()
            return r
        except Exception:
            return 0, 0
    if t == 'CURVES':
        try:
            m = oe.to_mesh()
            r = (len(m.vertices), len(m.polygons))
            oe.to_mesh_clear()
            if r[0] > 0:
                return r
        except Exception:
            pass
        try:
            return len(oe.data.points), 0
        except Exception:
            return 0, 0
    return 0, 0


def measure_objects(scene, vl):
    """returns {original object name: dict(own=bbox|None, own_v, own_f, inst=bbox|None, inst_n, inst_v)}"""
    w = _window()
    w.scene = scene
    w.view_layer = vl
    res = {}
    with all_visible(scene, vl):
        bpy.context.view_layer.update()
        scene.frame_set(scene.frame_current)     # particle systems are reset by the visibility change; re-evaluate them
        dg = bpy.context.evaluated_depsgraph_get()
        for inst in dg.object_instances:
            if not inst.is_instance:
                continue
            par = inst.parent.original if inst.parent is not None else None
            ob = inst.object
            if par is None or ob.type not in GEOM_TYPES:
                continue
            r = res.setdefault(par.name, dict(own=None, own_v=0, own_f=0, inst=None, inst_n=0, inst_v=0))
            r['inst'] = _union(r['inst'], _bbox_world(ob, inst.matrix_world))
            r['inst_n'] += 1
            nv, nf = _eval_counts(ob)
            r['inst_v'] += nv
        for ob in scene.objects:
            if ob.library is not None:
                continue
            oe = ob.evaluated_get(dg)
            r = res.setdefault(ob.name, dict(own=None, own_v=0, own_f=0, inst=None, inst_n=0, inst_v=0))
            if ob.type in GEOM_TYPES:
                nv, nf = _eval_counts(oe)
                r['own_v'], r['own_f'] = nv, nf
                r['own'] = _bbox_world(oe, oe.matrix_world)
            else:
                t = oe.matrix_world.translation
                r['own'] = ([t[0], t[1], t[2]], [t[0], t[1], t[2]])
    scene.frame_set(scene.frame_current)
    return res


def measure_orphans(done):
    """objects that are in no scene: not evaluated at all, so use data + basis matrices"""
    out = {}
    for ob in bpy.data.objects:
        if ob.library is not None or ob.name in done:
            continue
        m = ob.matrix_basis.copy()
        p = ob.parent
        chain = []
        while p is not None:
            chain.append(p)
            p = p.parent
        for p in chain:
            m = p.matrix_basis @ m
        r = dict(own=None, own_v=0, own_f=0, inst=None, inst_n=0, inst_v=0)
        if ob.type == 'MESH':
            r['own'] = _bbox_world(ob, m)
            r['own_v'] = len(ob.data.vertices)
            r['own_f'] = len(ob.data.polygons)
        else:
            t = m.translation
            r['own'] = ([t[0], t[1], t[2]], [t[0], t[1], t[2]])
        out[ob.name] = r
    return out


def visible_collections(vl, scene):
    """name -> (viewport_ok, render_ok) honouring exclude / eye / monitor / camera icons of all ancestors"""
    out = {}

    def walk(lc, vp, rd):
        col = lc.collection
        vp2 = vp and (not lc.exclude) and (not lc.hide_viewport) and (not col.hide_viewport)
        rd2 = rd and (not lc.exclude) and (not col.hide_render)
        out[col.name] = (vp2, rd2)
        for ch in lc.children:
            walk(ch, vp2, rd2)
    walk(vl.layer_collection, True, True)
    return out


def rule_export(ob, scene, vl, vis, faces):
    """independent re-computation of 'is this object on screen AND in the render' for the opened scene/view layer"""
    if ob.library is not None:
        return False, 'library data'
    if ob.name not in scene.objects:
        return False, 'not in the opened scene'
    if ob.hide_render:
        return False, 'camera icon (hide_render)'
    if ob.hide_viewport:
        return False, 'monitor icon (hide_viewport)'
    if ob.hide_get(view_layer=vl):
        return False, 'eye icon (hide in view layer)'
    if not ob.visible_camera:
        return False, 'ray visibility: not visible to camera'
    ok = False
    for col in ob.users_collection:
        if col.name in vis:
            vp, rd = vis[col.name]
        elif col == scene.collection:
            vp, rd = True, True
        else:
            vp, rd = False, False
        if vp and rd:
            ok = True
    if not ok:
        return False, 'collection excluded / hidden'
    t = ob.type
    if t in ('LIGHT', 'CAMERA', 'LATTICE', 'ARMATURE', 'SPEAKER', 'LIGHT_PROBE'):
        return False, 'not geometry (%s)' % t
    if t == 'EMPTY':
        if ob.instance_type == 'COLLECTION' and ob.instance_collection is not None:
            return True, 'collection instance'
        return False, 'empty without geometry'
    if t in ('CURVE', 'SURFACE', 'FONT') and faces == 0:
        return False, 'no renderable geometry (no bevel / extrude / fill)'
    if len(ob.particle_systems) and not (ob.show_instancer_for_viewport and ob.show_instancer_for_render):
        return False, 'particle emitter not drawn (Show Instancer off)'
    return True, 'visible in viewport and render'
# ==== MEASURE-END


# ---------------------------------------------------------------- finalize + manifest
def bake_cloth():
    objs = W.get('cloth_objs', [])
    if not objs:
        return
    t0 = time.time()
    scn = W['scn']
    vl = W['vl_final']
    w = _window()
    w.scene = scn
    w.view_layer = vl
    scn.frame_set(1)
    ok = False
    try:
        with bpy.context.temp_override(scene=scn, view_layer=vl, window=w):
            r = bpy.ops.ptcache.bake_all(bake=True)
        ok = (r == {'FINISHED'})
    except Exception as e:
        log('bake_all failed:', e)
    baked = [o for o in objs if o.modifiers['Cloth'].point_cache.is_baked]
    if len(baked) < len(objs):
        for o in objs:
            pc = o.modifiers['Cloth'].point_cache
            if pc.is_baked:
                continue
            with bpy.context.temp_override(scene=scn, view_layer=vl, window=w, point_cache=pc, active_object=o, object=o):
                bpy.ops.ptcache.bake(bake=True)
    log('cloth baked: %d / %d in %.1fs' % (len([o for o in objs if o.modifiers['Cloth'].point_cache.is_baked]), len(objs), time.time() - t0))


def app_of(ob):
    first = None
    try:
        first = next((s.material for s in ob.material_slots if s.material), None)
    except Exception:
        pass
    if first is None and hasattr(ob.data, 'materials') and ob.data is not None and len(ob.data.materials):
        first = ob.data.materials[0]
    return MATAPP.get(first.name) if first is not None and first.name in MATAPP else {'type': 'none'}


def r4(v):
    return [round(float(x), 4) for x in v]


def build_manifest(scn, vl):
    w = _window()
    meas = measure_objects(scn, vl)
    for sc in bpy.data.scenes:
        if sc == scn:
            continue
        m2 = measure_objects(sc, sc.view_layers[0])
        for k, v in m2.items():
            meas.setdefault(k, v)
    w.scene = scn
    w.view_layer = vl
    meas_orph = measure_orphans(set(meas))
    meas.update(meas_orph)
    vis = visible_collections(vl, scn)
    scenes_of = {}
    for sc in bpy.data.scenes:
        for ob in sc.objects:
            scenes_of.setdefault(ob.name, []).append(sc.name)
    rows, problems = [], []
    for ob in sorted([o for o in bpy.data.objects if o.library is None], key=lambda o: o.name):
        m = meas.get(ob.name)
        meta = META.get(ob.name)
        if meta is None:
            problems.append('no META for %s (%s)' % (ob.name, ob.type))
            meta = dict(tech='mesh', export=None, why='', app=None, split=None)
        faces = m['own_f'] if m else 0
        rule, reason = rule_export(ob, scn, vl, vis, faces)
        intent = meta['export'] if meta['export'] is not None else rule
        if intent != rule:
            problems.append('intent/rule mismatch %s: intent=%s rule=%s (%s)' % (ob.name, intent, rule, reason))
        app = meta.get('app') or app_of(ob)
        mn, mx = (m['own'] if m and m['own'] else ([0, 0, 0], [0, 0, 0]))
        own_n = 1
        row = {'name': ob.name, 'type': ob.type, 'technique': meta['tech'], 'should_export': bool(intent),
               'why': meta['why'] or reason, 'appearance': app}
        if meta.get('app_by_src'):
            row['appearance_by_source'] = meta['app_by_src']
        extra = {'parent': ob.parent.name if ob.parent else None, 'scenes': scenes_of.get(ob.name, []),
                 'collections': [c.name for c in ob.users_collection]}
        if m and m['inst'] is not None and meta.get('split') == 'particles':
            row['world_bbox_center'] = r4([(mn[i] + mx[i]) / 2 for i in range(3)])
            row['world_bbox_size'] = r4([mx[i] - mn[i] for i in range(3)])
            row['approx_vertex_count'] = int(m['own_v'])
            row['instances'] = 1
            row.update(extra)
            rows.append(row)
            imn, imx = m['inst']
            prow = {'name': ob.name + '#particles', 'type': 'PARTICLE_INSTANCES', 'technique': 'particle system instances of a collection (owner %s)' % ob.name,
                    'should_export': True, 'why': 'the instanced objects are visible even though the emitter itself is not drawn',
                    'appearance': {'type': 'image', 'image': IMG_FILE['leaf_alpha_512']} if False else {'type': 'procedural', 'dominant_rgb': MATAPP['M_FoliageProc']['dominant_rgb']},
                    'world_bbox_center': r4([(imn[i] + imx[i]) / 2 for i in range(3)]),
                    'world_bbox_size': r4([imx[i] - imn[i] for i in range(3)]),
                    'approx_vertex_count': int(m['inst_v']), 'instances': int(m['inst_n']), 'virtual': True, 'owner': ob.name,
                    'parent': None, 'scenes': scenes_of.get(ob.name, []), 'collections': extra['collections']}
            rows.append(prow)
            continue
        bb = m['own'] if m else None
        if m and m['inst'] is not None:
            bb = _union(bb, m['inst']) if (m['own_v'] or ob.type == 'EMPTY' or True) else m['inst']
            if ob.type == 'EMPTY':
                bb = m['inst']
        mn, mx = bb if bb else ([0, 0, 0], [0, 0, 0])
        row['world_bbox_center'] = r4([(mn[i] + mx[i]) / 2 for i in range(3)])
        row['world_bbox_size'] = r4([mx[i] - mn[i] for i in range(3)])
        row['approx_vertex_count'] = int((m['own_v'] if m else 0) + (m['inst_v'] if m else 0))
        n_inst = m['inst_n'] if m else 0
        row['instances'] = int(n_inst if n_inst else 1)
        if meta.get('inst_leaf') and n_inst and meta['inst_leaf'] != n_inst:
            problems.append('instance count %s: declared %s measured %s' % (ob.name, meta['inst_leaf'], n_inst))
        row.update(extra)
        if meta.get('hair_strands'):
            row['strands'] = meta['hair_strands']
        rows.append(row)
    return rows, problems


def finalize_and_save():
    scn = W['scn']
    vl = W['vl_final']
    w = _window()
    w.scene = scn
    w.view_layer = vl
    bake_cloth()
    scn.frame_set(FRAME_OPEN)
    bpy.context.view_layer.update()
    try:
        bpy.ops.file.make_paths_relative()
    except Exception as e:
        log('make_paths_relative:', e)
    path = os.path.join(OUT, 'festival.blend')
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=True, relative_remap=True)
    log('saved', path, '%.1f MB' % (os.path.getsize(path) / 1e6))


def standard_notes():
    return [
        'ROW CONVENTIONS: one row per local object of the .blend (library originals excluded; 2 virtual rows "<emitter>#particles" are added for hidden particle emitters). '
        'world_bbox_center / world_bbox_size are in metres, world axes (Z up), of the EVALUATED object at frame_current=%d (modifiers, constraints, drivers, '
        'animation, cloth cache, geometry nodes applied). The measurement lifts every hide/exclude flag temporarily so hidden objects get a real bbox too (restored afterwards).' % FRAME_OPEN,
        'INSTANCERS: collection-instance Empties, particle owners and Geometry-Nodes instancers are ONE row; world_bbox = union of all instances, approx_vertex_count = '
        'vertices of everything the row produces (all instances summed), instances = number of instanced mesh copies (3-level nested speaker = 12 leaf meshes). '
        'Plain Empties / lights / cameras / lattices: bbox size 0 (position only).',
        'approx_vertex_count of CURVES (hair) rows is the number of curve POINTS; GN Curve-to-Mesh hair counts evaluated mesh vertices. appearance = first material of the object '
        '(multi-material meshes: people = cloth slot, trees = trunk slot, bunting = 4 materials by face index). Colours are sRGB 0-1.',
        'BORDERLINE DECISIONS: Bezier guide / path curves without bevel are visible in the viewport but render nothing -> should_export=false. A particle owner whose emitter is not '
        'drawn is false but its particles are true (split row). A Curves (hair) object is true. Objects only reachable as instance sources (excluded SRC_Instances or collections '
        'in no scene) are false. Library-override objects are local objects and follow normal rules (the porta-toilet door is hidden by the override).',
        'ANIMATION at frame %d: lift platform (ease), ferris hub (linear, gondolas = Child Of + Copy Rotation), drone / parade float (Follow Path, linear offset), pyro flames (scale), '
        'moving-head fixtures (keys + drivers), jumping audience (keys + driver expressions), balloons (driver expressions), turbine rotors, street-banner shape keys, '
        'Build modifier on the LED ticker, Wave modifier on the pond. Cloth (14 flags, 4 canopies, 2 curtains) is baked into in-file caches frames 1-60 with a wind force field. '
        'Particle systems are not baked (they re-evaluate when the frame is set).' % FRAME_OPEN,
        'TEXTURES: all generated in the script (patterns + alpha cut-outs); 77 files = 4 at 4096px, PNG/JPG/TGA/BMP; image nodes use UV mapping, some through a Mapping node (tiling). '
        'Every material in the manifest is used by an object; materials are linked per mesh or per OBJECT slot (shared meshes with per-object materials).',
        'BLENDER VERSION BRANCHES in the script: Modifier inputs of Geometry Nodes (4.2: modifier[identifier]; 5.x: modifier.properties.inputs.<id>.value), Actions (4.2 action.fcurves; '
        '5.x layers/strips/channelbags), Material.use_nodes only when no node tree exists, EEVEE engine id in render_festival.py, Curves bounding box includes strand radius in 5.x only '
        '(hair bbox differs by 0.02 m), Mesh Boolean EXACT result differs by a few vertices (GN buildings).',
    ]


def write_manifest(rows, problems):
    scn = W['scn']
    ex = [r for r in rows if r['should_export']]
    notes = standard_notes() + list(NOTES)
    manifest = {
        'stage': 'festival', 'title': 'Large multi-stage outdoor festival venue (blind complex test)',
        'blender_version': bpy.app.version_string, 'active_scene': scn.name, 'active_view_layer': W['vl_final'].name,
        'frame_current': scn.frame_current,
        'stats': {'objects_total': len(rows), 'objects_should_export': len(ex),
                  'vertices_exported_rows_sum': int(sum(r['approx_vertex_count'] for r in ex)),
                  'materials': len(bpy.data.materials), 'images': len([i for i in bpy.data.images if i.source == 'FILE' and i.library is None]),
                  'images_4096': len([i for i in bpy.data.images if i.source == 'FILE' and i.library is None and max(i.size) >= 4096]),
                  'scenes': [s.name for s in bpy.data.scenes], 'view_layers': [v.name for v in scn.view_layers]},
        'objects': rows, 'notes': notes,
    }
    with open(os.path.join(OUT, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    return manifest


STEP_NAMES = ['build_sources', 'build_people_meshes', 'build_terrain', 'build_nature', 'build_main_stage', 'add_lift_riders',
              'build_substages', 'build_village', 'build_crowd', 'build_gn_buildings', 'build_rides', 'build_decor',
              'build_extras', 'build_library_use', 'build_hidden_states', 'build_other_scenes', 'build_camera_lights']


def main():
    log('Blender', bpy.app.version_string, 'output', OUT)
    os.makedirs(OUT, exist_ok=True)
    make_textures()
    if 'build_library' in globals():
        build_library()
    init_scene()
    make_std_materials()
    for nm in STEP_NAMES:
        fn = globals().get(nm)
        if fn is None:
            log('(step not written yet)', nm)
            continue
        t0 = time.time()
        fn()
        log('step %s done in %.1fs  objects=%d materials=%d' % (nm, time.time() - t0, len(bpy.data.objects), len(bpy.data.materials)))
        if STOP_AFTER and nm == STOP_AFTER:
            break
    finalize_and_save()
    rows, problems = build_manifest(W['scn'], W['vl_final'])
    mf = write_manifest(rows, problems)
    for p in problems[:60]:
        log('PROBLEM', p)
    log('problems: %d' % len(problems))
    log('stats', json.dumps(mf['stats']))
    log('total time %.1fs' % (time.time() - T0))


if __name__ == '__main__':
    main()
