# -*- coding: utf-8 -*-
"""
eval_kitbash.py  ―  初見の複雑ステージ「kitbash_courtyard(よそから持ってきた素材の寄せ集め)」の変換結果を、
ツールの自己申告(report.json)に頼らず判定する。

使い方（判定したい .blend を開いた Blender の中で動かす。設定を汚さないよう --factory-startup と
BLENDER_USER_RESOURCES/CONFIG/DATAFILES の隔離を付けること）:
    <Blender> -b <kitbash.blend> --factory-startup --python-exit-code 1 -P eval_kitbash.py -- \
        --manifest <manifest.json> --pmx <変換した.pmx> --out <判定結果.json> \
        [--report <report.json>] [--label 52] [--mmd-tools <blender_mmd_tools の親フォルダ>] [--baseline]

やること（PMX を自分で読む。report.json は「申告との食い違い」を見るためだけに使う）:
  1. PMX を 3 通りで読む: stage2pmx/pmx_reader.py(load・validate)、このファイル内の独立した最小パーサ
     (PMX 2.0/2.1 の仕様から書いたもの。stage2pmx のコードを使わない)、MMD Tools の reader(あれば)。
     数・頂点位置・面・材質・テクスチャ・ボーン名を突き合わせる。
  2. 正解の形: 開いている .blend を Blender に評価させ(depsgraph)、各オブジェクト・各インスタンスの
     ワールド頂点を PMX 座標 (x, z, y)*12.5 に直して、PMX に同じ位置の頂点があるか(KD 木)を調べる。
     同名オブジェクト(ローカルとライブラリの Lib_Bench)は (名前, ライブラリ) で区別する。
     CURVES(ヘア)のように頂点が一致しない物は、manifest の bbox の中に三角形があるかで調べる。
  3. should_export=false の物は、元のメッシュ(ワールド行列で置いた位置)が PMX に入っていないことを調べる。
  4. 見た目: 見つかった頂点が属する PMX 材質の diffuse / alpha / テクスチャを manifest の appearance と比べる。
     image は Blender が持っている画素(パック・生成画像も含む)と PMX のテクスチャの画素を比べ、さらに
     PMX の UV がそのオブジェクトの UV(Mapping の拡大込み)と一致するかを見る。
     color/emission は sRGB(manifest の rgb) と diffuse、transparent はアルファ、alpha_image は透明画素の有無。
  5. ボーン・モーフ・表示枠: 全頂点のボーンがそのパーツのボーンか、非表示モーフがそのパーツの材質だけを消すか。
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
import time
import types

sys.dont_write_bytecode = True  # outputs 配下に __pycache__ を作らない

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Matrix, kdtree  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, "..", "..", "stage2pmx"))
SCALE = 12.5
TOL = 0.02          # PMX 単位(= 1.6mm)
COVER_OK = 0.95
INST_OK = 0.9
HIDDEN_HIT = 0.5


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pmx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--mmd-tools", default="")
    ap.add_argument("--baseline", action="store_true")
    return ap.parse_args(argv)


def load_module(name, path):
    if os.path.dirname(path) not in sys.path:
        sys.path.insert(0, os.path.dirname(path))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def to_pmx(world):
    world = np.asarray(world, dtype=np.float64).reshape(-1, 3)
    return world[:, [0, 2, 1]] * SCALE


def from_pmx(p):
    p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
    return p[:, [0, 2, 1]] / SCALE


def srgb_to_lin(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(np.asarray(c, dtype=np.float64), 0, None)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def cdist(a, b):
    return float(np.max(np.abs(np.asarray(a[:3], float) - np.asarray(b[:3], float))))


def okey(ob):
    """オブジェクトの識別子(名前, ライブラリ)。同名のローカル/リンクを区別する。"""
    ob = ob.original if getattr(ob, "original", None) is not None else ob
    return (ob.name, ob.library.filepath if ob.library else None)


def rkey(row):
    return (row["name"], row.get("library"))


# ---------------------------------------------------------------------------
# 独立した最小 PMX パーサ(仕様から直接書いた。stage2pmx のコードは使わない)
# ---------------------------------------------------------------------------

class _R:
    def __init__(self, b):
        self.b = b
        self.p = 0

    def take(self, n):
        v = self.b[self.p:self.p + n]
        if len(v) != n:
            raise ValueError("ファイルが途中で切れている(位置 %d)" % self.p)
        self.p += n
        return v

    def u(self, f):
        st = struct.Struct("<" + f)
        v = st.unpack_from(self.b, self.p)
        self.p += st.size
        return v


def mini_parse(path):
    r = _R(open(path, "rb").read())
    if r.take(4) != b"PMX ":
        raise ValueError("PMX の印が無い")
    ver, = r.u("f")
    n, = r.u("B")
    g = r.u("%dB" % n)
    enc, addl, vi, ti, mi, bi, mo, ri = g[:8]

    def text():
        L, = r.u("i")
        return r.take(L).decode("utf-16-le" if enc == 0 else "utf-8")

    def idx(sz, signed=True):
        f = ({1: "b", 2: "h", 4: "i"} if signed else {1: "B", 2: "H", 4: "i"})[sz]
        return r.u(f)[0]
    M = {"version": ver, "encoding": enc, "additional_uv": addl, "index_sizes": list(g)}
    M["name"] = text(); text(); text(); text()
    nv, = r.u("i")
    pos = np.empty((nv, 3)); nor = np.empty((nv, 3)); uv = np.empty((nv, 2))
    bone0 = np.empty(nv, dtype=np.int64); wt = np.empty(nv, dtype=np.int64)
    for k in range(nv):
        a = r.u("8f")
        pos[k] = a[0:3]; nor[k] = a[3:6]; uv[k] = a[6:8]
        if addl:
            r.u("%df" % (4 * addl))
        w, = r.u("B")
        wt[k] = w
        if w == 0:
            bone0[k] = idx(bi)
        elif w == 1:
            bone0[k] = idx(bi); idx(bi); r.u("f")
        elif w in (2, 4):
            bone0[k] = idx(bi); [idx(bi) for _ in range(3)]; r.u("4f")
        elif w == 3:
            bone0[k] = idx(bi); idx(bi); r.u("f"); r.u("9f")
        else:
            raise ValueError("ウェイト種別 %d" % w)
        r.u("f")
    nf, = r.u("i")
    f = {1: "B", 2: "H", 4: "i"}[vi]
    faces = np.array(r.u("%d%s" % (nf, f)), dtype=np.int64).reshape(-1, 3)
    nt, = r.u("i")
    tex = [text() for _ in range(nt)]
    nm, = r.u("i")
    mats = []
    for _ in range(nm):
        m = {"name": text()}
        text()
        a = r.u("4f3ff3f")
        m["diffuse"] = a[0:4]; m["ambient"] = a[8:11]
        m["flags"], = r.u("B")
        r.u("4ff")
        m["texture"] = idx(ti); m["sphere"] = idx(ti); r.u("B")
        share, = r.u("B")
        m["toon"] = r.u("B")[0] if share else idx(ti)
        text()
        m["index_count"], = r.u("i")
        mats.append(m)
    nb, = r.u("i")
    bones = []
    for _ in range(nb):
        b = {"name": text()}
        text()
        b["pos"] = r.u("3f"); b["parent"] = idx(bi); r.u("i")
        fl, = r.u("H")
        b["flags"] = fl
        if fl & 1:
            idx(bi)
        else:
            r.u("3f")
        if fl & 0x300:
            idx(bi); r.u("f")
        if fl & 0x400:
            r.u("3f")
        if fl & 0x800:
            r.u("6f")
        if fl & 0x2000:
            r.u("i")
        if fl & 0x20:
            idx(bi); r.u("if")
            nl, = r.u("i")
            for _ in range(nl):
                idx(bi)
                lim, = r.u("B")
                if lim:
                    r.u("6f")
        bones.append(b)
    nmo, = r.u("i")
    morphs = []
    for _ in range(nmo):
        m = {"name": text()}
        text()
        m["panel"], m["kind"] = r.u("BB")
        c, = r.u("i")
        offs = []
        for _ in range(c):
            k = m["kind"]
            if k in (0, 9):
                offs.append(idx(mo)); r.u("f")
            elif k == 1:
                offs.append(idx(vi, False)); r.u("3f")
            elif k == 2:
                offs.append(idx(bi)); r.u("7f")
            elif 3 <= k <= 7:
                offs.append(idx(vi, False)); r.u("4f")
            elif k == 8:
                mi_ = idx(mi)
                op, = r.u("B")
                vals = r.u("28f")
                offs.append((mi_, op, vals))
            elif k == 10:
                offs.append(idx(ri)); r.u("B"); r.u("6f")
            else:
                raise ValueError("モーフ種別 %d" % k)
        m["offsets"] = offs
        morphs.append(m)
    nd, = r.u("i")
    frames = []
    for _ in range(nd):
        fr = {"name": text()}
        text()
        fr["special"], = r.u("B")
        c, = r.u("i")
        items = []
        for _ in range(c):
            t, = r.u("B")
            items.append((t, idx(bi) if t == 0 else idx(mo)))
        fr["items"] = items
        frames.append(fr)
    nr, = r.u("i")
    for _ in range(nr):
        text(); text(); idx(bi); r.u("BHB"); r.u("9f"); r.u("5f"); r.u("B")
    nj, = r.u("i")
    for _ in range(nj):
        text(); text(); r.u("B"); idx(ri); idx(ri); r.u("24f")
    M.update(positions=pos, normals=nor, uvs=uv, bone0=bone0, weight_types=wt, faces=faces, textures=tex,
             materials=mats, bones=bones, morphs=morphs, frames=frames, rigid=nr, joints=nj,
             trailing=len(r.b) - r.p)
    return M


# ---------------------------------------------------------------------------
# 画像
# ---------------------------------------------------------------------------
_IMG = {}


def image_array_file(path):
    """画像ファイルを (H, W, 4) の float 配列で返す(8bit 画像はファイルの値そのまま=sRGB のまま)。"""
    path = os.path.normpath(path)
    if path in _IMG:
        return _IMG[path]
    arr = None
    if os.path.isfile(path):
        img = bpy.data.images.load(path, check_existing=False)
        w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        arr = px.reshape(h, w, 4).astype(np.float64)
        if img.is_float and img.colorspace_settings.name != "Non-Color":
            # 16bit PNG・EXR などは Blender が線形の浮動小数で持つので、画面の値(sRGB)に直して比べる
            arr[..., :3] = lin_to_srgb(np.clip(arr[..., :3], 0, 1))
        bpy.data.images.remove(img)
    _IMG[path] = arr
    return arr


def image_array_blend(name):
    """.blend の中の画像(パック・生成・リンク切れでないファイル)の画素。浮動小数の画像は sRGB に直す。"""
    key = ("blend", name)
    if key in _IMG:
        return _IMG[key]
    img = bpy.data.images.get(name)
    arr = None
    if img is not None:
        try:
            w, h = img.size
            if w and h:
                px = np.empty(w * h * 4, dtype=np.float32)
                img.pixels.foreach_get(px)
                arr = px.reshape(h, w, 4).astype(np.float64)
                if img.is_float:
                    cs = img.colorspace_settings.name
                    if cs not in ("Non-Color",):
                        arr[..., :3] = lin_to_srgb(np.clip(arr[..., :3], 0, 1))
        except Exception:  # noqa: BLE001
            arr = None
    _IMG[key] = arr
    return arr


def sample(arr, uv_pmx):
    h, w = arr.shape[:2]
    u = np.mod(uv_pmx[:, 0], 1.0)
    v = np.mod(1.0 - uv_pmx[:, 1], 1.0)
    x = np.clip((u * w).astype(int), 0, w - 1)
    y = np.clip((v * h).astype(int), 0, h - 1)
    return arr[y, x]


def mode_color(px):
    q = np.round(np.clip(px[:, :3], 0, 1) * 8).astype(int)
    keys, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    k = int(np.argmax(cnt))
    return px[inv.ravel() == k, :3].mean(axis=0)


def palette(px, k=3):
    q = np.round(np.clip(px[:, :3], 0, 1) * 8).astype(int)
    keys, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(-cnt)[:k]
    return [px[inv.ravel() == i, :3].mean(axis=0) for i in order]


def file_sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# PMX の読み込みと検査
# ---------------------------------------------------------------------------

def read_pmx(args):
    reader = load_module("s2p_pmx_reader_eval", os.path.join(PKG, "pmx_reader.py"))
    pf = reader.load(args.pmx)
    problems = reader.validate(args.pmx, stage2pmx=not args.baseline, check_textures=True)
    generic = reader.validate(args.pmx, stage2pmx=False, check_textures=True)
    out = {
        "validate_problems": problems,
        "validate_generic_problems": generic,
        "vertices": int(len(pf.positions)),
        "faces": int(len(pf.faces)),
        "materials": len(pf.materials),
        "textures": len(pf.textures),
        "bones": len(pf.bones),
        "morphs": len(pf.morphs),
        "display_frames": [(f.name, bool(f.special), len(f.items)) for f in pf.display_frames],
        "file_size": os.path.getsize(args.pmx),
    }
    tex_missing = []
    tex_formats = collections.Counter()
    for t in pf.textures:
        p = reader.texture_file(args.pmx, t)
        if t and not os.path.isfile(p):
            tex_missing.append(t)
        tex_formats[os.path.splitext(t)[1].lower()] += 1
        if any(ord(ch) > 127 for ch in t):
            out.setdefault("non_ascii_texture_paths", []).append(t)
    out["texture_files_missing"] = tex_missing
    out["texture_extensions"] = dict(tex_formats)
    # MMD(DirectX9 / D3DX)が読める形式: bmp jpg png tga dds (+dib hdr pfm ppm)
    out["texture_unreadable_ext"] = [t for t in pf.textures if os.path.splitext(t)[1].lower()
                                     not in (".bmp", ".jpg", ".jpeg", ".png", ".tga", ".dds", ".dib")]
    return reader, pf, out


def cross_check_mini(args, pf):
    """独立パーサで読み、pmx_reader と突き合わせる。"""
    res = {"available": True}
    try:
        M = mini_parse(args.pmx)
    except Exception as exc:  # noqa: BLE001
        return {"available": True, "mismatches": ["独立パーサで読めない: %r" % exc]}
    mism = []

    def same(label, a, b):
        if a != b:
            mism.append("%s: pmx_reader=%r 独立パーサ=%r" % (label, a, b))
    same("頂点数", len(pf.positions), len(M["positions"]))
    same("面数", len(pf.faces), len(M["faces"]))
    same("テクスチャ", list(pf.textures), M["textures"])
    same("材質数", len(pf.materials), len(M["materials"]))
    same("ボーン名", [b.name for b in pf.bones], [b["name"] for b in M["bones"]])
    same("モーフ名", [m.name for m in pf.morphs], [m["name"] for m in M["morphs"]])
    same("表示枠", [(f.name, len(f.items)) for f in pf.display_frames], [(f["name"], len(f["items"])) for f in M["frames"]])
    if M["trailing"]:
        mism.append("ファイル末尾に余り %d バイト" % M["trailing"])
    if len(pf.positions) == len(M["positions"]):
        d = float(np.abs(np.asarray(pf.positions) - M["positions"]).max()) if len(M["positions"]) else 0.0
        du = float(np.abs(np.asarray(pf.uvs) - M["uvs"]).max()) if len(M["uvs"]) else 0.0
        res["max_pos_diff"] = d
        res["max_uv_diff"] = du
        if d > 1e-6 or du > 1e-6:
            mism.append("頂点位置/UV の差 %.3g / %.3g" % (d, du))
    if len(pf.faces) == len(M["faces"]) and not np.array_equal(np.asarray(pf.faces, dtype=np.int64), M["faces"]):
        mism.append("面の頂点番号が一致しない")
    if len(pf.materials) == len(M["materials"]):
        for i, (a, b) in enumerate(zip(pf.materials, M["materials"])):
            if a.name != b["name"] or a.texture != b["texture"] or a.face_count * 3 != b["index_count"] \
                    or np.abs(np.array(a.diffuse) - np.array(b["diffuse"])).max() > 1e-6:
                mism.append("材質[%d] %r が一致しない" % (i, a.name))
    res["mismatches"] = mism
    res["flags"] = [m["flags"] for m in M["materials"]]
    res["weight_types"] = dict(collections.Counter(M["weight_types"].tolist()))
    res["rigid"] = M["rigid"]
    res["joints"] = M["joints"]
    res["_M"] = M
    return res


def cross_check_mmdtools(args, pf):
    res = {"available": False}
    if os.environ.get("S2P_NO_ORACLE") == "1":
        res["note"] = "S2P_NO_ORACLE=1(MMD Tools との突き合わせは未実施)"
        return res
    if not args.mmd_tools or not os.path.isfile(os.path.join(args.mmd_tools, "mmd_tools", "core", "pmx", "__init__.py")):
        res["note"] = "MMD Tools のソース(mmd_tools/core/pmx/__init__.py)が %r に無い(突き合わせ未実施)" % args.mmd_tools
        return res
    if "opencc" not in sys.modules:
        op = types.ModuleType("opencc")
        op.OpenCC = lambda *a, **k: None
        sys.modules["opencc"] = op
    if args.mmd_tools not in sys.path:
        sys.path.insert(0, args.mmd_tools)
    import logging
    logging.disable(logging.CRITICAL)
    try:
        from mmd_tools.core import pmx as mpmx  # noqa
        m = mpmx.load(args.pmx)
    except Exception as exc:  # noqa: BLE001
        res["note"] = "MMD Tools で読めない: %r" % exc
        return res
    finally:
        logging.disable(logging.NOTSET)
    res["available"] = True
    mism = []
    for label, a, b in (("頂点数", len(pf.positions), len(m.vertices)), ("面数", len(pf.faces), len(m.faces)),
                        ("材質数", len(pf.materials), len(m.materials)), ("ボーン数", len(pf.bones), len(m.bones)),
                        ("モーフ数", len(pf.morphs), len(m.morphs))):
        if a != b:
            mism.append("%s %r / %r" % (label, a, b))
    res["mismatches"] = mism
    return res


# ---------------------------------------------------------------------------
# 正解の形(Blender に評価させる)
# ---------------------------------------------------------------------------

def mesh_local(ob_eval):
    me = ob_eval.to_mesh()
    try:
        n = len(me.vertices)
        co = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        if len(me.polygons):
            lv = np.empty(len(me.loops), dtype=np.int64)
            me.loops.foreach_get("vertex_index", lv)
            co = co[np.unique(lv)]     # ばらばらの頂点・辺だけの頂点は PMX に入らない(入れようがない)ので除く
        return co, len(me.polygons)
    finally:
        ob_eval.to_mesh_clear()


def gather_geometry():
    """持ち主(インスタンスなら一番外側のインスタンス元、そうでなければ自分)ごとに頂点群を集める。キーは (名前, ライブラリ)。"""
    dg = bpy.context.evaluated_depsgraph_get()
    geo = collections.defaultdict(list)
    cache = {}
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type not in {"MESH", "CURVE", "FONT", "SURFACE", "META"}:
            continue
        src = okey(ob)
        owner = okey(inst.parent) if (inst.is_instance and inst.parent) else src
        is_inst = bool(inst.is_instance and src != owner)
        ck = (src, ob.data.name if ob.data else "")
        if is_inst and ck in cache:
            loc, npoly = cache[ck]
        else:
            loc, npoly = mesh_local(ob)
            if is_inst:
                cache[ck] = (loc, npoly)
        if len(loc) == 0 or npoly == 0:
            continue
        M = np.array(inst.matrix_world.copy(), dtype=np.float64)
        w = loc @ M[:3, :3].T + M[:3, 3]
        geo[owner].append({"src": src, "inst": is_inst, "verts": w, "polys": npoly,
                           "matrix": M})
    return geo


def find_object(key):
    name, lib = key
    for ob in bpy.data.objects:
        if ob.name == name and ((ob.library.filepath if ob.library else None) == lib):
            return ob
    return None


def orig_world_polys(ob):
    """出してはいけない物の面(ワールド座標の頂点列)のリスト。"""
    if ob is None or ob.type != "MESH" or len(ob.data.polygons) == 0:
        return None
    co = np.empty(len(ob.data.vertices) * 3)
    ob.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(ob.matrix_world, dtype=np.float64)
    w = co @ M[:3, :3].T + M[:3, 3]
    return [w[list(p.vertices)] for p in ob.data.polygons]


def polys_found(matcher, polys):
    """面ごとに、その面の頂点だけでできた PMX の三角形があるか(三角形分割の向きに依らない)。"""
    found = 0
    tri_sets = None
    for poly in polys:
        hits = matcher.match(poly)
        cand = set(i for h in hits for i in h)
        if len(cand) < 3:
            continue
        if tri_sets is None:
            tri_sets = matcher.faces
        f = matcher.faces
        inside = np.isin(f, list(cand)).all(axis=1)
        if inside.any():
            found += 1
    return found


def orig_world_verts(ob):
    if ob is None or ob.type != "MESH" or len(ob.data.polygons) == 0:
        return None
    co = np.empty(len(ob.data.vertices) * 3)
    ob.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(ob.matrix_world, dtype=np.float64)
    return co @ M[:3, :3].T + M[:3, 3]


# ---------------------------------------------------------------------------
# 照合
# ---------------------------------------------------------------------------

class Matcher:
    def __init__(self, pf):
        self.pf = pf
        P = np.asarray(pf.positions, dtype=np.float64)
        self.P = P
        self.kd = kdtree.KDTree(len(P))
        for i, p in enumerate(P):
            self.kd.insert(p, i)
        self.kd.balance()
        vm = np.full(len(P), -1, dtype=np.int64)
        fm = np.empty(len(pf.faces), dtype=np.int64)
        start = 0
        for mi, m in enumerate(pf.materials):
            fm[start:start + m.face_count] = mi
            vm[np.asarray(pf.faces[start:start + m.face_count]).ravel()] = mi
            start += m.face_count
        self.vmat = vm
        self.fmat = fm
        self.faces = np.asarray(pf.faces, dtype=np.int64)
        self.tri_c = P[self.faces].mean(axis=1) if len(self.faces) else np.zeros((0, 3))

    def match(self, world, tol=TOL):
        Q = to_pmx(world)
        return [[i for _, i, _ in self.kd.find_range(q, tol)] for q in Q]


def coverage(hits):
    return (sum(1 for h in hits if h) / len(hits)) if hits else 0.0


def material_vote(matcher, hits):
    c = collections.Counter()
    for h in hits:
        for m in {int(matcher.vmat[i]) for i in h}:
            c[m] += 1
    n = max(1, len(hits))
    return [(m, k / n) for m, k in c.most_common()]


def faces_of(matcher, vset, mat):
    sel = matcher.fmat == mat
    f = matcher.faces[sel]
    inside = np.isin(f, list(vset)).all(axis=1) if vset else np.zeros(len(f), bool)
    return f[inside]


class Appearance:
    def __init__(self, reader, pf, args, blend_dir, report):
        self.reader = reader
        self.pf = pf
        self.args = args
        self.blend_dir = blend_dir
        self.report = report or {}

    def tex_path(self, mat):
        m = self.pf.materials[mat]
        if m.texture < 0 or m.texture >= len(self.pf.textures):
            return None
        return self.reader.texture_file(self.args.pmx, self.pf.textures[m.texture])

    def texture_stats(self, matcher, mat, vset):
        p = self.tex_path(mat)
        if not p:
            return None
        arr = image_array_file(p)
        if arr is None:
            return {"missing": p}
        f = faces_of(matcher, vset, mat)
        uv = np.asarray(self.pf.uvs, dtype=np.float64)
        if len(f) == 0:
            pts = uv[list(vset)] if vset else uv[:1]
        else:
            cen = uv[f].mean(axis=1)
            pts = np.concatenate([cen, (uv[f] * 0.8 + cen[:, None, :] * 0.2).reshape(-1, 2)])
        px = sample(arr, pts)
        return {"file": os.path.basename(p), "mean": px[:, :3].mean(axis=0).tolist(), "mode": mode_color(px).tolist(),
                "palette": [c.tolist() for c in palette(px)], "alpha_transparent_frac": float((arr[..., 3] < 0.5).mean()),
                "std": float(px[:, :3].std()), "size": list(arr.shape[1::-1]), "uv_points": int(len(pts))}

    def judge(self, app, matcher, mat, vset):
        pf = self.pf
        m = pf.materials[mat]
        d = {"pmx_material": m.name, "diffuse": [round(x, 4) for x in m.diffuse]}
        ts = self.texture_stats(matcher, mat, vset)
        if ts:
            d["texture"] = ts
        t = app.get("type")
        diff = np.array(m.diffuse[:3])
        eff_mean = eff_mode = None
        if ts and "mean" in ts:
            eff_mean = np.array(ts["mean"]) * diff
            eff_mode = np.array(ts["mode"]) * diff
        notes = []
        verdict = "ok"
        if t in ("image", "alpha_image"):
            if app.get("file_missing"):
                # 元が壊れている(リンク切れ)。Blender でもピンク。レポートで手作業として知らされているか
                listed = any(app["image"] in s for s in self.report.get("manual", []))
                d["listed_in_manual"] = listed
                return ("source-problem" if listed else "wrong"), dict(d, notes=["画像ファイルが元から無い(リンク切れ)"])
            if not ts or "mean" not in ts:
                return "wrong", dict(d, why="テクスチャが無い(画像が貼られていない)")
            a = image_array_file(self.tex_path(mat))
            b = image_array_blend(app["image"])
            if b is None:
                b = image_array_file(os.path.join(self.blend_dir, "textures", app["image"]))
            if b is None:
                return "wrong", dict(d, why="元画像の画素が取れない %s" % app["image"])
            if a.shape[:2] != b.shape[:2]:
                verdict = "wrong"
                notes.append("画像サイズが違う %s vs %s" % (a.shape, b.shape))
            else:
                mad = float(np.abs(a[..., :3] - b[..., :3]).mean())
                d["pixel_mean_abs_diff_vs_blender_pixels"] = round(mad, 5)
                if mad > 3 / 255:
                    verdict = "wrong"
                    notes.append("元画像と中身が違う")
            if np.abs(diff - 1).max() > 0.05:
                notes.append("diffuse が白でない(画像に色が掛かる)")
            if t == "alpha_image" and ts["alpha_transparent_frac"] < 0.05:
                verdict = "wrong"
                notes.append("画像に透明部分が無い")
            if t == "image" and app["image"] == "plate_rgba_opaque.png" and ts["alpha_transparent_frac"] > 0.0:
                verdict = "wrong"
                notes.append("不透明のはずが透明部分がある")
            if app.get("emission"):
                if verdict == "ok":
                    verdict = "format-limit"
                notes.append("発光の光り方は PMX に無い(色だけ)")
        elif t == "procedural":
            target = np.array(app["dominant_rgb"])
            if eff_mean is None:
                e = cdist(diff, target)
                verdict = "ok" if e < 0.12 else "wrong"
                notes.append("ベイクされず単色")
            else:
                pal = [np.array(c) * diff for c in ts["palette"]]
                e = min([cdist(eff_mean, target), cdist(eff_mode, target)] + [cdist(c, target) for c in pal])
                d["err_vs_dominant_srgb"] = round(e, 3)
                d["err_mean_vs_dominant"] = round(cdist(eff_mean, target), 3)
                if e > 0.2:
                    verdict = "wrong"
                    notes.append("ベイク画像の色が dominant_rgb から遠い")
                if ts["std"] < 0.002 and np.ptp(eff_mean) < 0.02 and abs(eff_mean[0] - 0.8) < 0.05:
                    verdict = "gray"
        elif t in ("color", "emission", "transparent"):
            srgb = np.array(app["rgb"])
            lin = srgb_to_lin(srgb)
            if eff_mean is not None:
                e = min(cdist(eff_mean, srgb), cdist(eff_mode, srgb))
                d["encoding"] = "texture(sRGB)"
            else:
                e_l, e_s = cdist(diff, lin), cdist(diff, srgb)
                d["encoding"] = "diffuse=linear" if e_l < e_s else "diffuse=sRGB"
                e = e_s
                d["gamma_gap_if_linear"] = round(e_l, 3)
            d["color_err_vs_srgb"] = round(e, 3)
            if e > 0.06:
                verdict = "wrong"
                notes.append("色が違う(sRGB の見た目と %.3f ずれる)" % e)
            if t == "emission":
                listed = any(m.name in s or (app.get("material") or "") in s for s in self.report.get("warnings", []))
                d["emission_listed_in_report"] = listed
                if verdict == "ok":
                    verdict = "format-limit"
                notes.append("発光の光り方は PMX に無い(色だけ)")
            if t == "transparent":
                want = float(app.get("alpha", 1.0))
                d["alpha"] = round(m.diffuse[3], 3)
                if abs(m.diffuse[3] - want) > 0.05:
                    verdict = "wrong"
                    notes.append("アルファ %.2f(期待 %.2f)" % (m.diffuse[3], want))
        else:
            notes.append("appearance=%s は判定対象外" % t)
        if (m.texture < 0 and np.ptp(m.diffuse[:3]) < 0.01 and abs(m.diffuse[0] - 0.8) < 0.02
                and t in ("image", "alpha_image", "procedural") and verdict not in ("source-problem",)):
            verdict = "gray"
        if notes:
            d["notes"] = notes
        return verdict, d


def eval_uv_check(matcher, pf, ob_eval, M, mat_index, uv_name, scale=(1.0, 1.0)):
    """PMX の UV が、Blender の UV(Mapping の拡大込み)と一致する割合。タイルなので 1 の剰余で比べる。"""
    me = ob_eval.to_mesh()
    try:
        lay = me.uv_layers.get(uv_name) if uv_name else (me.uv_layers.active if me.uv_layers else None)
        if lay is None:
            return None
        lay_name = lay.name          # to_mesh_clear の後に lay を読むと解放済みのメモリを読んで落ちるので、先に控える
        n = len(me.vertices)
        co = np.empty(n * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        w = co @ M[:3, :3].T + M[:3, 3]
        hits = matcher.match(w)
        luv = np.empty(len(me.loops) * 2)
        lay.data.foreach_get("uv", luv)
        luv = luv.reshape(-1, 2)
        lvi = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", lvi)
    finally:
        ob_eval.to_mesh_clear()
    uvs = np.asarray(pf.uvs, dtype=np.float64)
    ok = tot = 0
    for li in range(len(lvi)):
        u, v = luv[li]
        want = np.array([u * scale[0], 1.0 - v * scale[1]])
        cands = [i for i in hits[lvi[li]] if matcher.vmat[i] == mat_index]
        if not cands:
            continue
        tot += 1
        dd = np.abs(uvs[cands] - want)
        dd = np.minimum(np.mod(dd, 1.0), 1.0 - np.mod(dd, 1.0))
        if (dd.max(axis=1) < 2e-3).any():
            ok += 1
    return {"layer": lay_name if uv_name is None else uv_name, "match": round(ok / max(1, tot), 3), "loops": tot}


def winding_check(matcher, pf, vset):
    if not vset:
        return None
    f = matcher.faces
    inside = np.isin(f, list(vset)).all(axis=1)
    f = f[inside]
    if len(f) == 0:
        return None
    P = matcher.P
    N = np.asarray(pf.normals, dtype=np.float64)
    ng = np.cross(P[f[:, 1]] - P[f[:, 0]], P[f[:, 2]] - P[f[:, 0]])
    nv = N[f].sum(axis=1)
    dots = (ng * nv).sum(axis=1)
    good = np.abs(dots) > 1e-12
    return round(float((dots[good] > 0).mean()), 3) if good.any() else None


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    t0 = time.time()
    man = json.load(open(args.manifest, encoding="utf-8"))
    blend_dir = os.path.dirname(os.path.abspath(args.manifest))
    report = json.load(open(args.report, encoding="utf-8")) if args.report and os.path.isfile(args.report) else {}
    reader, pf, pmxinfo = read_pmx(args)
    mini = cross_check_mini(args, pf)
    MINI = mini.pop("_M", None)
    xcheck = cross_check_mmdtools(args, pf)
    matcher = Matcher(pf)
    appr = Appearance(reader, pf, args, blend_dir, report)
    geo = gather_geometry()
    rows = {rkey(o): o for o in man["objects"]}
    # 材質名 → manifest の行(インスタンスの元の見た目に使う)
    results = []
    found_vertices = set()
    obj_vertices = {}   # 行キー -> PMX 頂点番号の集合(パーツ検査用)

    for o in man["objects"]:
        key = rkey(o)
        name = o["name"]
        label = name + (" [lib]" if o.get("library") else "")
        r = {"name": label, "type": o["type"], "technique": o["technique"], "should_export": o["should_export"]}
        entries = geo.get(key, [])
        own = [e for e in entries if not e["inst"]]
        inst = [e for e in entries if e["inst"]]
        visible_instances = o.get("instance_output") and (o["should_export"] or o.get("instance_output_visible"))

        if not o["should_export"]:
            ob = find_object(key)
            w = orig_world_verts(ob)
            if w is not None and len(w):
                hits = matcher.match(w)
                cov = coverage(hits)
                vote = material_vote(matcher, hits)
                r["coverage"] = round(cov, 3)
                r["materials"] = [(pf.materials[m].name if m >= 0 else None, round(f, 2)) for m, f in vote[:3]]
                polys = orig_world_polys(ob)
                nf = polys_found(matcher, polys)
                r["faces_found"] = "%d/%d" % (nf, len(polys))
                # 頂点が半分以上見つかり、かつ面の半分以上がそのまま PMX にある(ブーリアンの切り口と頂点が重なるだけの物は除く)
                r["wrongly_included"] = bool(cov >= HIDDEN_HIT and nf >= max(1, len(polys) * 0.5))
            else:
                r["wrongly_included"] = False
                r["note"] = "形が無い(面の無いメッシュ・カーブ・ライト等)"
            # 近くの三角形(参考)
            c_pmx = to_pmx(o["world_bbox_center"])[0]
            half = to_pmx(np.array(o["world_bbox_size"]) / 2 + 0.01)[0]
            inbox = np.all(np.abs(matcher.tri_c - c_pmx) <= np.abs(half), axis=1) if len(matcher.tri_c) else np.zeros(0, bool)
            r["triangles_inside_bbox"] = int(inbox.sum())
            if not visible_instances:
                results.append(r)
                continue
        # ---- 入っているべき物 ----
        groups = []
        if o["should_export"] and own and o.get("approx_vertex_count", 0) > 0 and o["type"] != "EMPTY":
            groups.append(("own", own, o.get("appearance", {})))
        by_src = collections.defaultdict(list)
        for e in inst:
            by_src[e["src"]].append(e)
        for src, es in sorted(by_src.items(), key=lambda kv: str(kv[0])):
            srow = rows.get(src)
            app = o.get("appearance_instances") or (srow.get("appearance") if srow else None)
            if o["technique"].startswith("collection_instance_empty_linked") and srow:
                app = srow.get("appearance")
                if src[0] == "Lib_Bench":
                    app = {"type": "image", "image": "wood_lib.jpg"}
            groups.append(("inst:%s%s" % (src[0], " [lib]" if src[1] else ""), es, app))

        gres = []
        all_hit_idx = set()
        ok = True
        if o["type"] == "CURVES":
            # ヘアカーブ: 頂点は一致しないので、bbox の中に三角形があるか
            c_pmx = to_pmx(o["world_bbox_center"])[0]
            half = np.abs(to_pmx(np.array(o["world_bbox_size"]) / 2 + 0.05)[0])     # 毛の柱の太さ(半径 0.01〜)の分だけ余裕を見る
            inbox = np.all(np.abs(matcher.tri_c - c_pmx) <= half, axis=1)
            mats = collections.Counter(int(x) for x in matcher.fmat[inbox])
            g = {"group": "curves_region", "triangles_inside_bbox": int(inbox.sum()),
                 "materials": [(pf.materials[k].name, v) for k, v in mats.most_common(4)]}
            # 苔の緑の材質があるか
            want = np.array(o["appearance"]["rgb"])
            green = [k for k in mats if cdist(pf.materials[k].diffuse, want) < 0.08]
            g["present"] = bool(green)
            if not green:
                ok = False
            else:
                # 毛を細い柱にした頂点は、Blender の評価後のメッシュには無い(depsgraph が CURVES の to_mesh を出さない)ので、
                # bbox の中の毛の材質の頂点を『正解の形に当たった頂点』として数える(迷子の頂点の数に入れない)
                sel = inbox & np.isin(matcher.fmat, green)
                hair_vs = [int(v) for v in np.unique(matcher.faces[sel])]
                found_vertices.update(hair_vs)
                all_hit_idx.update(hair_vs)
            gres.append(g)
        for gname, es, app in groups:
            g = {"group": gname, "count_expected": len(es)}
            present = 0
            hits_all = []
            for e in es:
                h = matcher.match(e["verts"])
                c = coverage(h)
                if c >= (COVER_OK if gname == "own" else INST_OK):
                    present += 1
                hits_all.extend(h)
            g["coverage"] = round(coverage(hits_all), 4)
            g["count_found"] = present
            vote = material_vote(matcher, hits_all)
            g["materials"] = [(pf.materials[m].name if m >= 0 else None, round(f, 3)) for m, f in vote[:3]]
            vset = {i for h in hits_all for i in h}
            all_hit_idx |= vset
            need = len(es) if gname == "own" else math.ceil(len(es) * 0.98)
            g["present"] = present >= need
            if not g["present"]:
                ok = False
            if app and app.get("type") not in (None, "none") and vote:
                if o.get("appearance_parts") and gname == "own":
                    pv = []
                    for part in o["appearance_parts"]:
                        best = None
                        for mi, frac in vote:
                            if mi < 0:
                                continue
                            vs = {i for i in vset if matcher.vmat[i] == mi}
                            v, detail = appr.judge(part, matcher, mi, vs)
                            if v in ("ok", "format-limit"):
                                best = (v, detail)
                                break
                        pv.append(best or ("wrong", {"notes": ["スロット %d の色の材質が無い" % part["slot"]]}))
                    v = "ok" if all(x[0] == "ok" for x in pv) else "wrong"
                    g["appearance_verdict"] = v
                    g["appearance_detail"] = {"parts": [x[1] for x in pv]}
                else:
                    mi = vote[0][0]
                    vset_m = {i for i in vset if matcher.vmat[i] == mi}
                    v, detail = appr.judge(app, matcher, mi, vset_m)
                    g["appearance_expected"] = app
                    g["appearance_verdict"] = v
                    g["appearance_detail"] = detail
                if g["appearance_verdict"] in ("wrong", "gray"):
                    ok = False
            gres.append(g)
        if not groups and o["type"] != "CURVES":
            r["note"] = "比べる形が無い(評価結果に形が無い)"
            ok = False
        r["groups"] = gres
        found_vertices |= all_hit_idx
        obj_vertices[key] = all_hit_idx
        r["winding_vs_normals"] = winding_check(matcher, pf, all_hit_idx)
        # 画像の物: PMX の UV が Blender の UV(Mapping 込み)か
        app0 = o.get("appearance", {})
        if (o["should_export"] and app0.get("type") in ("image", "alpha_image") and own and not app0.get("no_uv_map")
                and not app0.get("file_missing") and gres and gres[0].get("materials")):
            ob = find_object(key)
            if ob is not None:
                mname = gres[0]["materials"][0][0]
                mi = [i for i, m in enumerate(pf.materials) if m.name == mname][0]
                sc = app0.get("mapping_scale") or [1, 1, 1]
                dg = bpy.context.evaluated_depsgraph_get()
                res_uv = eval_uv_check(matcher, pf, ob.evaluated_get(dg), own[0]["matrix"], mi, app0.get("uv_map_used"), sc[:2])
                r["uv_check"] = res_uv
                if res_uv and res_uv["match"] < 0.99:
                    ok = False
                    r["uv_note"] = "PMX の UV が Blender の UV%s と一致しない" % (" x%s" % sc[:2] if sc[:2] != [1, 1] else "")
        # NoUV: Blender は UV(0,0) の 1 画素の色。PMX の実効色と比べる
        if app0.get("no_uv_map") and gres and gres[0].get("appearance_detail"):
            arr = image_array_blend(app0["image"])
            if arr is not None:
                px00 = arr[0, 0, :3]
                dt = gres[0]["appearance_detail"]
                eff = np.array(dt.get("texture", {}).get("mean", [0, 0, 0])) * np.array(dt["diffuse"][:3])
                r["nouv_blender_color"] = [round(x, 3) for x in px00]
                r["nouv_pmx_mean"] = [round(x, 3) for x in eff]
                r["nouv_std"] = dt.get("texture", {}).get("std")
                r["nouv_err"] = round(cdist(eff, px00), 3)
        # 中心
        if all_hit_idx and own and o["type"] not in ("EMPTY",):
            idx = set()
            for e in own:
                for h in matcher.match(e["verts"]):
                    idx.update(h)
            if idx:
                pts = from_pmx(matcher.P[list(idx)])
                cen = (pts.min(axis=0) + pts.max(axis=0)) / 2
                dc = float(np.linalg.norm(cen - np.array(o["world_bbox_center"])))
                r["pmx_bbox_center_world"] = [round(x, 3) for x in cen]
                r["center_dist_vs_manifest"] = round(dc, 3)
                if dc > 0.05 and not inst:
                    r["center_note"] = "manifest の中心と 5cm 以上ずれる"
        c_pmx = to_pmx(o["world_bbox_center"])[0]
        half = np.abs(to_pmx(np.array(o["world_bbox_size"]) / 2 + 0.05)[0])
        r["triangles_inside_bbox"] = int(np.all(np.abs(matcher.tri_c - c_pmx) <= half, axis=1).sum())
        r["own_vertices_blender"] = int(sum(len(e["verts"]) for e in own))
        if not o["should_export"]:
            # 発生元は出さないが複製は出す行(Petal_Emitter)
            r["instances_ok"] = ok
            r["exported_ok_instances"] = ok
        else:
            r["exported_ok"] = ok
        results.append(r)

    # ---- パーツ(ボーン・非表示モーフ) ----
    bone0 = MINI["bone0"] if MINI is not None else np.asarray(pf.bone_indices)
    parts = []
    rep_parts = {p["name"]: p for p in report.get("parts", [])}
    mats_by_bone = collections.defaultdict(set)
    for fi, mi in enumerate(matcher.fmat):
        for vi in matcher.faces[fi]:
            mats_by_bone[int(bone0[vi])].add(int(mi))
    morph_mats = {}
    if MINI is not None:
        for m in MINI["morphs"]:
            if m["kind"] == 8:
                morph_mats[m["name"]] = sorted({o[0] for o in m["offsets"]})
    shared_bones = []
    for key, vset in obj_vertices.items():
        if not vset:
            continue
        bones = collections.Counter(int(bone0[i]) for i in vset)
        if len(bones) > 1:
            shared_bones.append((key[0], {pf.bones[b].name: c for b, c in bones.items()}))
    bone_objs = collections.defaultdict(list)
    for key, vset in obj_vertices.items():
        if vset:
            b = collections.Counter(int(bone0[i]) for i in vset).most_common(1)[0][0]
            bone_objs[pf.bones[b].name].append(key[0] + (" [lib]" if key[1] else ""))
    merged_different_objects = {b: v for b, v in bone_objs.items() if len(set(v)) < len(v) or
                                (len(v) > 1 and len({n.replace(' [lib]', '') for n in v}) < len(v))}
    morph_issues = []
    for fr_m in (MINI["morphs"] if MINI else []):
        ms = morph_mats.get(fr_m["name"], [])
        if not ms:
            morph_issues.append("%s: 対象材質なし" % fr_m["name"])
    # 材質が複数のボーンにまたがる(モーフで消すと他のパーツまで消える)
    mat_bones = collections.defaultdict(set)
    for fi, mi in enumerate(matcher.fmat):
        mat_bones[int(mi)].add(int(bone0[matcher.faces[fi][0]]))
    mats_shared_by_parts = [pf.materials[k].name for k, v in mat_bones.items() if len(v) > 1]
    rig = {
        "bones": len(pf.bones),
        "morphs": len(pf.morphs),
        "frames": pmxinfo["display_frames"],
        "objects_split_over_bones": shared_bones[:10],
        "bones_with_multiple_objects": {k: v for k, v in bone_objs.items() if len(v) > 1},
        "materials_shared_by_parts": mats_shared_by_parts,
        "morph_issues": morph_issues,
        "weight_types": mini.get("weight_types"),
    }

    # ---- まとめ ----
    exp = [r for r in results if r["should_export"]]
    hid = [r for r in results if not r["should_export"]]
    wrong_app, format_limit, source_problem = [], [], []
    for r in exp + [r for r in hid if "groups" in r]:
        for g in r.get("groups", []):
            v = g.get("appearance_verdict")
            if v in ("wrong", "gray"):
                wrong_app.append("%s[%s]: %s %s" % (r["name"], g["group"], v, (g.get("appearance_detail") or {}).get("notes", "")))
            elif v == "format-limit":
                format_limit.append("%s[%s]" % (r["name"], g["group"]))
            elif v == "source-problem":
                source_problem.append("%s[%s]" % (r["name"], g["group"]))
    missing = []
    for r in exp:
        gs = r.get("groups", [])
        if not gs:
            missing.append(r["name"] + "(形なし)")
            continue
        for g in gs:
            if not g.get("present"):
                missing.append("%s[%s] %s/%s" % (r["name"], g["group"], g.get("count_found", g.get("triangles_inside_bbox")), g.get("count_expected", "-")))
    for r in hid:
        if "groups" in r and not r.get("instances_ok", True):
            missing.append("%s(複製した形)" % r["name"])
    wrongly = [r["name"] for r in hid if r.get("wrongly_included")]
    uv_bad = {r["name"]: r["uv_check"] for r in exp if r.get("uv_note")}
    stray = np.setdiff1d(np.arange(len(pf.positions)), np.fromiter(found_vertices, dtype=np.int64)) if len(pf.positions) else np.zeros(0)
    stray_mats = collections.Counter(int(matcher.vmat[i]) for i in stray)
    gray_mats = [m.name for m in pf.materials if m.texture < 0 and np.ptp(m.diffuse[:3]) < 0.01 and abs(m.diffuse[0] - 0.8) < 0.02]
    summary = {
        "label": args.label, "pmx": args.pmx, "blender": bpy.app.version_string,
        "expected_objects": len(exp),
        "exported_ok": sum(1 for r in exp if r.get("exported_ok")),
        "missing": missing,
        "wrongly_included": wrongly,
        "wrong_appearance": wrong_app,
        "format_limit_only": format_limit,
        "source_problem": source_problem,
        "uv_mismatch": uv_bad,
        "stray_vertices": int(len(stray)),
        "stray_by_material": {(pf.materials[k].name if k >= 0 else "none"): v for k, v in stray_mats.most_common(10)},
        "default_gray_materials": gray_mats,
        "winding_vs_normals": {r["name"]: r.get("winding_vs_normals") for r in exp},
        "rig": rig,
        "pmx": pmxinfo,
        "independent_parser_crosscheck": mini,
        "mmdtools_crosscheck": xcheck,
        "sec": round(time.time() - t0, 1),
    }
    if report:
        excl = {e.get("object"): e.get("reason") for e in report.get("excluded", [])}
        summary["report_claims"] = {"manual": report.get("manual"), "warnings": report.get("warnings"),
                                    "excluded": excl, "counts": report.get("counts"), "readback": report.get("readback"),
                                    "previews": report.get("previews")}
        exp_names = {r["name"] for r in exp}
        summary["report_vs_truth"] = {
            "listed_excluded_but_should_export": sorted(n for n in excl if n in exp_names),
            "wrongly_included_not_listed": [n for n in wrongly if n not in excl],
            "counts_match": report.get("counts", {}).get("vertices") == pmxinfo["vertices"]
                            and report.get("counts", {}).get("faces") == pmxinfo["faces"],
        }
    out = {"summary": summary, "objects": results}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    s = summary
    print("[eval_kitbash] %s 期待 %d / OK %d / 欠け %d / 誤って入った %d / 見た目NG %d / format-limit %d / source-problem %d / UV不一致 %d / validate問題 %d / 独立パーサ不一致 %d / MMDTools %s / %.1fs" % (
        args.label, s["expected_objects"], s["exported_ok"], len(s["missing"]), len(s["wrongly_included"]),
        len(s["wrong_appearance"]), len(s["format_limit_only"]), len(s["source_problem"]), len(uv_bad),
        len(pmxinfo["validate_problems"]), len(mini.get("mismatches", [])),
        "未実施" if not xcheck.get("available") else "不一致 %d" % len(xcheck.get("mismatches", [])), s["sec"]))
    for k in ("missing", "wrongly_included", "wrong_appearance"):
        for x in s[k]:
            print("   %s: %s" % (k, x))
    for k, v in uv_bad.items():
        print("   uv_mismatch: %s %s" % (k, v))


main()
