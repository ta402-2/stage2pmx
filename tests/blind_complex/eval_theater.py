# -*- coding: utf-8 -*-
"""
eval_theater.py  ―  初見の複雑ステージ「劇場・舞台(プロセニアム・シーン2つ・ビューレイヤー2つ)」の変換結果を、
ツールの自己申告(report.json)に頼らず判定する。tests/blind/eval_live.py を元に、劇場の manifest の書式
(rgb は sRGB・procedural は dominant_rgb・pack 画像の控えは reference_images/)と、次の追加検査に合わせて改造した:
  ・CURVES(ヘアカーブ)は評価後の制御点の近くに PMX の三角形があるかで判定(depsgraph の to_mesh が使えないため)
  ・パーティクルの粒(Confetti)の数、パーツのボーン・非表示モーフが同じ頂点集合を指しているか
  ・複数材質のインスタンス(座席=布+フレーム)は、manifest の画像を貼った材質を選んで見た目を判定

使い方（判定したい .blend を開いた Blender の中で動かす。設定を汚さないよう --factory-startup と
BLENDER_USER_RESOURCES/CONFIG/DATAFILES の隔離を付けること）:
    <Blender> -b <theater.blend> --factory-startup --python-exit-code 1 -P eval_theater.py -- \
        --manifest <manifest.json> --pmx <変換した.pmx> --out <判定結果.json> \
        [--report <report.json>] [--label 52] [--mmd-tools <blender_mmd_tools の親フォルダ>] [--baseline]

やること（すべて PMX を自分で読んで確かめる。report.json は「申告との食い違い」を見るためだけに使う）:
  1. PMX を stage2pmx/pmx_reader.py の load・validate で読み、MMD Tools の reader でも読んで中身を突き合わせる。
  2. 正解の形: 開いている .blend を Blender 自身に評価させ(depsgraph)、各オブジェクト・各インスタンスの
     ワールド頂点を PMX 座標 (x, z, y)*12.5 に直して、PMX の頂点に同じ位置があるか(KD木)を調べる。
     さらに PMX 側で見つかった頂点の境界ボックス中心を manifest の world_bbox_center と比べる。
  3. should_export=false の物は、元のメッシュ(位置は location 側)が PMX に入っていないことを調べる。
  4. 見た目: 見つかった頂点が属する PMX 材質の diffuse / alpha / テクスチャを、manifest の appearance と比べる。
     image は元画像と画素比較、procedural はベイク画像を面の中心 UV で拾った平均色(と最多色)、
     color/emission は diffuse(リニアのまま=MMD Tools 流 か sRGB か)、transparent はアルファ、
     alpha_image は透明画素の有無。uv_used がある物は、PMX の UV がそのマップの値かを調べる。
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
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
TOL = 0.02          # PMX 単位(= 1.6mm)。同じ評価結果なら float32 の誤差しか出ない
COVER_OK = 0.95     # オブジェクトの頂点のうち PMX に見つかった割合がこれ以上なら「入っている」
INST_OK = 0.9       # インスタンス1個分の判定
HIDDEN_HIT = 0.5    # 出してはいけない物の頂点がこれ以上見つかったら「入ってしまっている」


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pmx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--mmd-tools", default="")
    ap.add_argument("--baseline", action="store_true", help="MMD Tools の素の書き出し(stage2pmx の約束は検査しない)")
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


# ---------------------------------------------------------------------------
# 画像
# ---------------------------------------------------------------------------
_IMG = {}


def image_array(path):
    """画像を (H, W, 4) の float 配列で返す(8bit 画像はファイルの値そのまま=sRGB のまま)。"""
    path = os.path.normpath(path)
    if path in _IMG:
        return _IMG[path]
    arr = None
    if os.path.isfile(path):
        img = bpy.data.images.load(path, check_existing=False)
        w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        arr = px.reshape(h, w, 4)
        bpy.data.images.remove(img)
    _IMG[path] = arr
    return arr


def sample(arr, uv_pmx):
    """PMX の UV(v は上が 0)で画像を拾う。繰り返し(タイル)扱い。"""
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
    out = {
        "validate_problems": problems,
        "vertices": int(len(pf.positions)),
        "faces": int(len(pf.faces)),
        "materials": len(pf.materials),
        "textures": len(pf.textures),
        "bones": [b.name for b in pf.bones],
        "morphs": [(m.name, m.kind, len(m.offsets) if m.offsets else m.count) for m in pf.morphs],
        "display_frames": [(f.name, f.special, len(f.items)) for f in pf.display_frames],
    }
    tex_missing = []
    for t in pf.textures:
        if t and not os.path.isfile(reader.texture_file(args.pmx, t)):
            tex_missing.append(t)
    out["texture_files_missing"] = tex_missing
    # 骨とモーフの揃い方: 全頂点のボーンが範囲内か、各パーツボーンに頂点が付いているか
    bi = np.asarray(pf.bone_indices)
    used = collections.Counter(bi.tolist())
    out["bone_vertex_counts"] = {pf.bones[k].name if 0 <= k < len(pf.bones) else str(k): v for k, v in used.items()}
    morph_mats = []
    for m in pf.morphs:
        if m.kind == 8:
            morph_mats.append((m.name, sorted({o.material for o in m.offsets})))
    out["morph_materials"] = morph_mats
    return reader, pf, out


def cross_check_mmdtools(args, pf):
    """MMD Tools の reader(答え合わせ専用)でも読み、数と中身を突き合わせる。"""
    res = {"available": False}
    if os.environ.get("S2P_NO_ORACLE") == "1":
        res["note"] = "S2P_NO_ORACLE=1(MMD Tools との突き合わせは未実施)"
        return res
    if not args.mmd_tools or not os.path.isdir(args.mmd_tools):
        res["note"] = "MMD Tools のソースが指定されていない"
        return res
    if not os.path.isfile(os.path.join(args.mmd_tools, "mmd_tools", "core", "pmx", "__init__.py")):
        res["note"] = "MMD Tools のソース(mmd_tools/core/pmx/__init__.py)が %s に無い" % args.mmd_tools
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
    except Exception as exc:  # pragma: no cover
        res["note"] = "MMD Tools を読み込めない: %r" % exc
        return res
    t0 = time.time()
    m = mpmx.load(args.pmx)
    logging.disable(logging.NOTSET)
    res["available"] = True
    res["sec"] = round(time.time() - t0, 2)
    mism = []

    def same(label, a, b):
        if a != b:
            mism.append("%s: pmx_reader=%r MMD Tools=%r" % (label, a, b))
    same("頂点数", len(pf.positions), len(m.vertices))
    same("面数", len(pf.faces), len(m.faces))
    same("テクスチャ数", len(pf.textures), len(m.textures))
    same("材質数", len(pf.materials), len(m.materials))
    same("ボーン数", len(pf.bones), len(m.bones))
    same("モーフ数", len(pf.morphs), len(m.morphs))
    same("表示枠数", len(pf.display_frames), len(m.display))
    if len(pf.positions) == len(m.vertices):
        co = np.array([v.co for v in m.vertices], dtype=np.float64)
        uv = np.array([v.uv for v in m.vertices], dtype=np.float64)
        d = float(np.abs(co - pf.positions).max()) if len(co) else 0.0
        du = float(np.abs(uv - pf.uvs).max()) if len(uv) else 0.0
        if d > 1e-5:
            mism.append("頂点位置の差 最大 %.6g" % d)
        if du > 1e-6:
            mism.append("UV の差 最大 %.6g" % du)
        res["max_pos_diff"] = d
        res["max_uv_diff"] = du
    if len(pf.faces) == len(m.faces):
        mf = np.array(m.faces, dtype=np.int64)[:, ::-1]   # MMD Tools は読み込み時に逆順にする
        if not np.array_equal(mf, np.asarray(pf.faces, dtype=np.int64)):
            mism.append("面の頂点番号が一致しない")
    if len(pf.materials) == len(m.materials):
        for i, (a, b) in enumerate(zip(pf.materials, m.materials)):
            if a.name != b.name:
                mism.append("材質[%d] 名前 %r / %r" % (i, a.name, b.name))
            if np.abs(np.array(a.diffuse) - np.array(b.diffuse)).max() > 1e-5:
                mism.append("材質[%d] diffuse %r / %r" % (i, a.diffuse, b.diffuse))
            if a.face_count * 3 != b.vertex_count:
                mism.append("材質[%d] 面数 %d / %d" % (i, a.face_count * 3, b.vertex_count))
            if a.texture != b.texture:
                mism.append("材質[%d] テクスチャ番号 %d / %d" % (i, a.texture, b.texture))
    if len(pf.textures) == len(m.textures):
        for i, (a, b) in enumerate(zip(pf.textures, m.textures)):
            pa = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(args.pmx)), a.replace("\\", os.sep)))
            if os.path.normpath(b.path) != pa:
                mism.append("テクスチャ[%d] %r / %r" % (i, pa, b.path))
    names_a = [b.name for b in pf.bones]
    names_b = [b.name for b in m.bones]
    if names_a != names_b:
        mism.append("ボーン名が一致しない")
    res["mismatches"] = mism
    return res


# ---------------------------------------------------------------------------
# 正解の形(Blender に評価させる)
# ---------------------------------------------------------------------------

def mesh_world_verts(ob_eval, mat):
    me = ob_eval.to_mesh()
    try:
        n = len(me.vertices)
        co = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        npoly = len(me.polygons)
    finally:
        ob_eval.to_mesh_clear()
    if n == 0:
        return co, 0
    M = np.array(mat, dtype=np.float64)
    w = co @ M[:3, :3].T + M[:3, 3]
    return w, npoly


def gather_geometry():
    """depsgraph を回して、持ち主(一番外側のインスタンス元 or 自分)ごとに頂点群を集める。"""
    dg = bpy.context.evaluated_depsgraph_get()
    geo = collections.defaultdict(list)   # owner -> [dict(src, inst, verts, polys)]
    local_cache = {}
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type not in {"MESH", "CURVE", "FONT", "SURFACE", "META"}:
            continue
        if inst.is_instance:
            owner = inst.parent.original.name if inst.parent else ob.original.name
        else:
            owner = ob.original.name
        src = ob.original.name if ob.original else ob.name
        key = (src, ob.data.name if ob.data else "", inst.is_instance)
        mat = inst.matrix_world.copy()
        if inst.is_instance and src != owner and key in local_cache:
            loc, npoly = local_cache[key]
        else:
            loc, npoly = mesh_world_verts(ob, Matrix.Identity(4))
            if inst.is_instance and src != owner:
                local_cache[key] = (loc, npoly)
        if len(loc) == 0 or npoly == 0:
            continue
        M = np.array(mat, dtype=np.float64)
        w = loc @ M[:3, :3].T + M[:3, 3]
        geo[owner].append({"src": src, "inst": bool(inst.is_instance and src != owner), "verts": w, "polys": npoly})
    return geo


def hidden_world_verts(ob):
    """出してはいけない物: 元データ + location 側の行列(評価されない除外コレクション対策)。"""
    if ob.type not in {"MESH", "CURVE", "FONT"}:
        return None
    if ob.type == "MESH":
        me = ob.data
        if len(me.polygons) == 0:
            return None
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
    else:
        return None
    M = ob.matrix_world
    if ob.parent is None and M == Matrix.Identity(4) and ob.matrix_basis != Matrix.Identity(4):
        M = ob.matrix_basis
    M = np.array(M, dtype=np.float64)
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

    def match(self, world):
        """world 頂点ごとに、同じ位置の PMX 頂点番号の集合を返す。"""
        Q = to_pmx(world)
        hits = []
        for q in Q:
            r = self.kd.find_range(q, TOL)
            hits.append([i for _, i, _ in r])
        return hits


def coverage(hits):
    if not hits:
        return 0.0
    return sum(1 for h in hits if h) / len(hits)


def material_vote(matcher, hits):
    """各材質が何割の頂点をカバーしているか。"""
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
    def __init__(self, reader, pf, args, blend_dir):
        self.reader = reader
        self.pf = pf
        self.args = args
        self.blend_dir = blend_dir

    def tex_path(self, mat):
        m = self.pf.materials[mat]
        if m.texture < 0 or m.texture >= len(self.pf.textures):
            return None
        return self.reader.texture_file(self.args.pmx, self.pf.textures[m.texture])

    def texture_stats(self, matcher, mat, vset):
        """その物の面の中心 UV でテクスチャを拾った平均色・最多色(sRGB のまま)。"""
        p = self.tex_path(mat)
        if not p:
            return None
        arr = image_array(p)
        if arr is None:
            return {"missing": p}
        f = faces_of(matcher, vset, mat)
        uv = np.asarray(self.pf.uvs, dtype=np.float64)
        if len(f) == 0:
            pts = uv[list(vset)] if vset else uv[:1]
        else:
            # 面ごとに中心と3点を拾う(小さい面の模様も拾えるよう)
            cen = uv[f].mean(axis=1)
            pts = np.concatenate([cen, (uv[f] * 0.8 + cen[:, None, :] * 0.2).reshape(-1, 2)])
        px = sample(arr, pts)
        return {"file": os.path.basename(p), "mean": px[:, :3].mean(axis=0).tolist(), "mode": mode_color(px).tolist(),
                "palette": [c.tolist() for c in palette(px)], "alpha_min": float(arr[..., 3].min()), "alpha_transparent_frac": float((arr[..., 3] < 0.5).mean()),
                "std": float(px[:, :3].std()), "size": list(arr.shape[1::-1])}

    def judge(self, app, matcher, mat, vset, extra=None):
        """manifest の appearance 1つを、PMX 材質 mat で判定する。戻り値 (verdict, detail)。
        verdict: ok / format-limit / wrong / gray"""
        pf = self.pf
        m = pf.materials[mat]
        d = {"pmx_material": m.name, "diffuse": [round(x, 4) for x in m.diffuse],
             "ambient": [round(x, 4) for x in m.ambient]}
        ts = self.texture_stats(matcher, mat, vset)
        if ts:
            d["texture"] = ts
        t = app.get("type")
        diff = np.array(m.diffuse[:3])
        if ts and "mean" in ts:
            eff_mean = np.array(ts["mean"]) * diff
            eff_mode = np.array(ts["mode"]) * diff
        else:
            eff_mean = eff_mode = None
        notes = []
        verdict = "ok"
        if t == "image" or t == "alpha_image":
            src = os.path.join(self.blend_dir, "textures", app["image"])
            if not os.path.isfile(src):   # pack されただけの画像は reference_images/ に控えがある
                src = os.path.join(self.blend_dir, "reference_images", app["image"])
            if not ts or "mean" not in ts:
                return "wrong", dict(d, why="テクスチャが無い(画像が貼られていない)")
            a = image_array(self.tex_path(mat))
            b = image_array(src)
            if b is None:
                return "wrong", dict(d, why="元画像が無い %s" % src)
            if a.shape != b.shape:
                return "wrong", dict(d, why="画像サイズが違う %s vs %s" % (a.shape, b.shape))
            mad = float(np.abs(a - b).mean())
            d["pixel_mean_abs_diff_vs_source"] = round(mad, 5)
            d["source_sha"] = file_sha(src)
            d["pmx_tex_sha"] = file_sha(self.tex_path(mat))
            if mad > 2 / 255:
                verdict = "wrong"
                notes.append("元画像と中身が違う")
            if np.abs(diff - 1).max() > 0.05:
                notes.append("diffuse が白でない(画像に色が掛かる)")
            if t == "alpha_image":
                if ts["alpha_transparent_frac"] < 0.05:
                    verdict = "wrong"
                    notes.append("画像に透明部分が無い")
        elif t == "procedural":
            target = np.array(app.get("dominant_rgb_srgb") or app["dominant_rgb"])
            if eff_mean is None:
                cand = lin_to_srgb(diff)  # 単色に落とされた場合
                d["flat_as_srgb"] = cand.tolist()
                e = min(cdist(diff, target), cdist(cand, target))
                verdict = "ok" if e < 0.12 else "wrong"
                notes.append("ベイクされず単色")
            else:
                pal = [np.array(c) * diff for c in ts["palette"]]
                e = min([cdist(eff_mean, target), cdist(eff_mode, target)] + [cdist(c, target) for c in pal])
                d["err_vs_dominant_srgb"] = round(e, 3)
                if e > 0.2:
                    verdict = "wrong"
                    notes.append("ベイク画像の色が dominant_rgb から遠い")
                if ts["std"] < 0.002 and np.ptp(target) > 0.1 and np.ptp(eff_mean) < 0.02:
                    verdict = "gray"
        elif t in ("color", "emission", "transparent"):
            srgb = np.array(app.get("rgb_srgb") or app["rgb"])   # theater の manifest は rgb が sRGB の表示値
            lin = srgb_to_lin(srgb)
            if eff_mean is not None:
                # 画像の画素はそのまま画面の値(sRGB)として表示されるので、sRGB とだけ比べる
                e = min(cdist(eff_mean, srgb), cdist(eff_mode, srgb))
                d["encoding"] = "texture(sRGB)"
                d["gamma_gap"] = round(e, 3)
            else:
                e_l, e_s = cdist(diff, lin), cdist(diff, srgb)
                d["encoding"] = "diffuse=linear(MMD Tools 流)" if e_l <= e_s else "diffuse=sRGB"
                d["err_if_linear"] = round(e_l, 3)
                e = e_s
                # MMD は色管理をしないので diffuse の値がそのまま画面の明るさの元になる。
                # Blender の見た目(sRGB)との差 = MMD で暗く/明るく見える量の目安
                d["gamma_gap"] = round(e_s, 3)
            d["color_err"] = round(e, 3)
            if e > 0.08:
                verdict = "wrong"
                notes.append("色が違う")
            if t == "emission":
                if verdict == "ok":
                    verdict = "format-limit"
                notes.append("発光の光り方は PMX に無い(色だけ)")
            if t == "transparent":
                want = float(app.get("alpha", 1.0))
                d["alpha"] = round(m.diffuse[3], 3)
                if abs(m.diffuse[3] - want) > 0.1:
                    verdict = "wrong"
                    notes.append("アルファ %.2f(期待 %.2f)" % (m.diffuse[3], want))
        else:
            notes.append("appearance=%s は判定対象外" % t)
        # 灰色(既定材質のまま)の検出
        if (m.texture < 0 and np.allclose(m.diffuse[:3], m.diffuse[0], atol=0.01)
                and t in ("image", "alpha_image", "procedural")):
            verdict = "gray"
        if notes:
            d["notes"] = notes
        return verdict, d


def choose_material(appr, app, vote):
    """manifest が画像を期待するなら、頂点の 10% 以上を覆う材質のうちその画像を貼った物を選ぶ(座席=布+フレーム)。"""
    if app.get("type") in ("image", "alpha_image"):
        for m, f in vote:
            if m < 0 or f < 0.1:
                continue
            p = appr.tex_path(m)
            if p and os.path.basename(p).lower() == app["image"].lower():
                return m
        for m, f in vote:
            if m >= 0 and f >= 0.1 and appr.tex_path(m):
                return m
    return vote[0][0]


def curves_points_world(name):
    """CURVES(ヘアカーブ)の評価後の制御点(ワールド)。"""
    ob = bpy.data.objects.get(name)
    if ob is None or ob.type != "CURVES":
        return None
    dg = bpy.context.evaluated_depsgraph_get()
    oe = ob.evaluated_get(dg)
    att = oe.data.attributes.get("position")
    if att is None:
        return None
    co = np.empty(len(att.data) * 3, dtype=np.float64)
    att.data.foreach_get("vector", co)
    co = co.reshape(-1, 3)
    M = np.array(oe.matrix_world, dtype=np.float64)
    return co @ M[:3, :3].T + M[:3, 3]


def parts_check(pf, matcher):
    """パーツのボーン(全ての親以外)と『消_』材質モーフが、同じ頂点集合を指しているか。"""
    bi = np.asarray(pf.bone_indices).reshape(len(pf.positions), -1)[:, 0] if len(pf.positions) else np.array([])
    out = {"bones": len(pf.bones), "morphs": len(pf.morphs), "pairs": [], "bad": []}
    morph_by_name = {m.name: m for m in pf.morphs if m.kind == 8}
    for k, b in enumerate(pf.bones):
        if k == 0:
            continue
        bv = set(np.nonzero(bi == k)[0].tolist())
        cands = [m for n, m in morph_by_name.items() if n.startswith("消_")]
        # ボーンの頂点の材質集合
        bm = sorted({int(matcher.vmat[i]) for i in bv})
        hit = None
        for m in cands:
            mm = sorted({o.material for o in m.offsets})
            if mm == bm:
                hit = m.name
                break
        rec = {"bone": b.name, "vertices": len(bv), "materials": len(bm), "morph": hit}
        out["pairs"].append(rec)
        if not bv or hit is None:
            out["bad"].append(rec)
    # 1つの材質が2つ以上のパーツにまたがっていないか(またがると『消す』が他のパーツも消す)
    mat_owner = collections.defaultdict(set)
    for i, mi in enumerate(matcher.vmat.tolist()):
        mat_owner[mi].add(int(bi[i]))
    out["materials_shared_by_parts"] = [pf.materials[m].name for m, s in mat_owner.items() if m >= 0 and len(s) > 1]
    return out


def uv_layer_check(matcher, pf, ob, mat_index, used, others):
    """PMX の UV が、どの UV マップの値になっているか(頂点の位置ごとに候補 UV を突き合わせる)。"""
    me = ob.data
    M = np.array(ob.matrix_world, dtype=np.float64)
    co = np.array([v.co[:] for v in me.vertices], dtype=np.float64)
    w = co @ M[:3, :3].T + M[:3, 3]
    hits = matcher.match(w)
    uvs = np.asarray(pf.uvs, dtype=np.float64)
    res = {}
    for name in [used] + list(others):
        lay = me.uv_layers.get(name)
        if lay is None:
            continue
        ok = n = 0
        for loop in me.loops:
            uv = lay.data[loop.index].uv
            want = np.array([uv[0], 1.0 - uv[1]])
            cands = [i for i in hits[loop.vertex_index] if matcher.vmat[i] == mat_index]
            n += 1
            if any(np.abs(uvs[i] - want).max() < 1e-3 for i in cands):
                ok += 1
        res[name] = round(ok / max(1, n), 3)
    return res


def winding_check(matcher, pf, vset):
    """面の並び順から出した向きと、頂点法線の向きが揃っている割合。"""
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
    reader, pf, pmxinfo = read_pmx(args)
    xcheck = cross_check_mmdtools(args, pf)
    matcher = Matcher(pf)
    appr = Appearance(reader, pf, args, blend_dir)
    geo = gather_geometry()
    rows = {o["name"]: o for o in man["objects"]}
    results = []
    found_vertices = set()

    def eval_group(entries):
        allw = np.concatenate([e["verts"] for e in entries])
        hits = matcher.match(allw)
        return allw, hits

    for o in man["objects"]:
        name = o["name"]
        r = {"name": name, "type": o["type"], "should_export": o["should_export"]}
        if not o["should_export"]:
            ob = bpy.data.objects.get(name)
            w = hidden_world_verts(ob) if ob else None
            if w is not None and len(w):
                hits = matcher.match(w)
                cov = coverage(hits)
                vote = material_vote(matcher, hits)
                r["coverage"] = round(cov, 3)
                r["materials"] = [(pf.materials[m].name if m >= 0 else None, round(f, 2)) for m, f in vote[:3]]
                own = [ms.name for ms in ob.data.materials if ms] if ob.type == "MESH" else []
                r["wrongly_included"] = bool(cov >= HIDDEN_HIT and (not own or any(
                    pf.materials[m].name.split(".")[0] in own for m, f in vote if m >= 0 and f >= HIDDEN_HIT)))
                if r["wrongly_included"]:
                    mi = vote[0][0]
                    r["pmx_material"] = pf.materials[mi].name
                    r["pmx_diffuse"] = [round(x, 3) for x in pf.materials[mi].diffuse]
            else:
                r["wrongly_included"] = False
                r["note"] = "形が無い/評価対象外"
            results.append(r)
            continue

        if o["type"] == "CURVES":
            # ヘアカーブ: 評価後の制御点の 3cm 以内に PMX の頂点があるか
            pts = curves_points_world(name)
            if pts is None or not len(pts):
                r["note"] = "CURVES の点を取れない"
                r["exported_ok"] = False
            else:
                Q = to_pmx(pts)
                hits_c = [matcher.kd.find_range(q, 0.03 * SCALE) for q in Q]
                near = [bool(h) for h in hits_c]
                cov = sum(near) / len(near)
                if cov >= 0.9:
                    # 制御点の近くの頂点(毛を細い柱にした頂点)は、『正解の形に当たった頂点』として数える(迷子の頂点に入れない)
                    found_vertices.update(int(i) for h in hits_c for _co, i, _d in h)
                r["curves_points"] = len(pts)
                r["curves_coverage_3cm"] = round(cov, 3)
                r["groups"] = [{"group": "curves", "count_expected": o.get("instances", 1), "count_found": int(cov >= 0.9) * int(o.get("instances", 1)),
                                "coverage": round(cov, 3), "present": cov >= 0.9}]
                r["exported_ok"] = cov >= 0.9
            results.append(r)
            continue
        entries = geo.get(name, [])
        own = [e for e in entries if not e["inst"]]
        inst = [e for e in entries if e["inst"]]
        groups = []
        # 自分の形
        if own and o.get("approx_vertex_count", 0) > 0:
            groups.append(("own", own, o.get("appearance", {})))
        elif own and o.get("approx_vertex_count", 0) == 0:
            # 例: パーティクルの発生元(レンダーで非表示)。PMX に入っていたら誤り
            w, hits = eval_group(own)
            cov = coverage(hits)
            vote = material_vote(matcher, hits)
            r["own_mesh_should_be_hidden"] = {"coverage": round(cov, 3),
                                              "materials": [(pf.materials[m].name if m >= 0 else None, round(f, 2)) for m, f in vote[:2]],
                                              "wrongly_included": cov >= HIDDEN_HIT}
            if cov >= HIDDEN_HIT:
                m0 = vote[0][0]
                r["own_mesh_should_be_hidden"]["pmx_diffuse"] = [round(x, 3) for x in pf.materials[m0].diffuse]
                r["own_mesh_should_be_hidden"]["bbox_center_world"] = [round(x, 3) for x in w.mean(axis=0)]
        # インスタンス(元ごと)
        by_src = collections.defaultdict(list)
        for e in inst:
            by_src[e["src"]].append(e)
        for src, es in sorted(by_src.items()):
            srow = rows.get(src)
            app = srow.get("appearance") if srow else None
            groups.append(("inst:" + src, es, app))

        gres = []
        all_hit_idx = set()
        all_found_world = []
        ok = True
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
                for hh, wv in zip(h, e["verts"]):
                    if hh:
                        all_found_world.append(wv)
            cov = coverage(hits_all)
            g["coverage"] = round(cov, 4)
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
                mi = choose_material(appr, app, vote)
                vset_m = {i for i in vset if matcher.vmat[i] == mi}
                v, detail = appr.judge(app, matcher, mi, vset_m)
                g["appearance_expected"] = app
                g["appearance_verdict"] = v
                g["appearance_detail"] = detail
                if v in ("wrong", "gray"):
                    ok = False
            gres.append(g)
        if not groups:
            r["note"] = "比べる形が無い(評価結果に形が無い)"
            ok = False
        r["groups"] = gres
        found_vertices |= all_hit_idx
        r["winding_vs_normals"] = winding_check(matcher, pf, all_hit_idx)
        if o.get("uv_used") and bpy.data.objects.get(name) and gres and gres[0]["materials"]:
            mname = gres[0]["materials"][0][0]
            mi = [i for i, m in enumerate(pf.materials) if m.name == mname][0]
            others = [u for u in o.get("uv_layers", []) if u != o["uv_used"]]
            r["uv_layer_match"] = uv_layer_check(matcher, pf, bpy.data.objects[name], mi, o["uv_used"], others)
            if r["uv_layer_match"].get(o["uv_used"], 0) < 0.99:
                ok = False
                r["uv_note"] = "PMX の UV が %s の値になっていない" % o["uv_used"]
        # manifest の中心と、PMX で見つかった頂点の境界ボックス中心
        if all_hit_idx:
            if own and o.get("approx_vertex_count", 0) > 0 and o["type"] != "EMPTY":
                idx = set()
                for e in own:
                    for h in matcher.match(e["verts"]):
                        idx.update(h)
            else:
                idx = all_hit_idx
            pts = from_pmx(matcher.P[list(idx)])
            cen = (pts.min(axis=0) + pts.max(axis=0)) / 2
            dc = float(np.linalg.norm(cen - np.array(o["world_bbox_center"])))
            r["pmx_bbox_center_world"] = [round(x, 3) for x in cen]
            r["center_dist_vs_manifest"] = round(dc, 3)
            if dc > 0.05 and o["type"] != "EMPTY" and not inst:
                r["center_note"] = "manifest の中心と 5cm 以上ずれる"
        # 三角形が manifest の中心の近くにあるか(単純な位置検査)
        c_pmx = to_pmx(o["world_bbox_center"])[0]
        tri_c = matcher.P[matcher.faces].mean(axis=1) if not hasattr(matcher, "_tc") else matcher._tc
        matcher._tc = tri_c
        near = int((np.linalg.norm(tri_c - c_pmx, axis=1) < 1.0 * SCALE).sum())
        r["triangles_within_1m_of_manifest_center"] = near
        # 頂点数(参考)
        n_own = sum(len(e["verts"]) for e in own)
        r["own_vertices_blender"] = n_own
        if o.get("approx_vertex_count") and own and abs(n_own - o["approx_vertex_count"]) > 0:
            r["vertex_count_note"] = "Blender 評価 %d / manifest %d" % (n_own, o["approx_vertex_count"])
        r["exported_ok"] = ok
        results.append(r)

    # 追加: パーティクルの粒(manifest に行は無いが、レンダーには写る)
    extras = {}
    ce = [e for e in geo.get("Confetti_Emitter", []) if e["inst"]]
    if ce:
        found = 0
        for e in ce:
            h_ = matcher.match(e["verts"])
            if coverage(h_) >= INST_OK:
                found += 1
                found_vertices.update(i for hh in h_ for i in hh)      # 紙吹雪の粒の頂点も『正解の形に当たった頂点』
        extras["confetti_particles"] = {"expected": len(ce), "found": found}
    extras["parts"] = parts_check(pf, matcher)
    # まとめ
    exp = [r for r in results if r["should_export"]]
    hid = [r for r in results if not r["should_export"]]
    wrong_app = []
    format_limit = []
    for r in exp:
        for g in r.get("groups", []):
            v = g.get("appearance_verdict")
            if v in ("wrong", "gray"):
                wrong_app.append("%s[%s]: %s %s" % (r["name"], g["group"], v, g["appearance_detail"].get("notes", "")))
            elif v == "format-limit":
                format_limit.append("%s[%s]" % (r["name"], g["group"]))
    missing = []
    for r in exp:
        gs = r.get("groups", [])
        if not gs:
            missing.append(r["name"] + "(形なし)")
            continue
        for g in gs:
            if not g["present"]:
                missing.append("%s[%s] %d/%d" % (r["name"], g["group"], g["count_found"], g["count_expected"]))
    wrongly = [r["name"] for r in hid if r.get("wrongly_included")]
    gamma = {}
    for r in exp:
        for g in r.get("groups", []):
            dt = g.get("appearance_detail") or {}
            if "gamma_gap" in dt:
                gamma[dt["pmx_material"]] = (dt["encoding"], dt["gamma_gap"])
    windings = {r["name"]: r.get("winding_vs_normals") for r in exp}
    for r in exp:
        s = r.get("own_mesh_should_be_hidden")
        if s and s["wrongly_included"]:
            wrongly.append(r["name"] + "(発生元メッシュ)")
    # PMX にあるのに、どの正解の形にも当たらない頂点
    stray = np.setdiff1d(np.arange(len(pf.positions)), np.fromiter(found_vertices, dtype=np.int64))
    stray_mats = collections.Counter(int(matcher.vmat[i]) for i in stray)
    # 材質ごとの灰色(テクスチャなし・無彩色)
    gray_mats = []
    for i, m in enumerate(pf.materials):
        if m.texture < 0 and np.ptp(m.diffuse[:3]) < 0.01 and abs(m.diffuse[0] - 0.8) < 0.05:
            gray_mats.append(m.name)
    summary = {
        "label": args.label,
        "pmx": args.pmx,
        "blender": bpy.app.version_string,
        "expected_objects": len(exp),
        "exported_ok": sum(1 for r in exp if r.get("exported_ok")),
        "missing": missing,
        "wrongly_included": wrongly,
        "wrong_appearance": wrong_app,
        "format_limit_only": format_limit,
        "stray_vertices": int(len(stray)),
        "stray_by_material": {(pf.materials[k].name if k >= 0 else "none"): v for k, v in stray_mats.most_common(10)},
        "default_gray_materials": gray_mats,
        "gamma_gap_by_material": gamma,
        "flat_materials_darker_in_mmd_over_0.1": sorted(k for k, (e, g) in gamma.items() if e.startswith("diffuse") and g > 0.1),
        "winding_vs_normals": windings,
        "uv_layer_match": {r["name"]: r["uv_layer_match"] for r in exp if "uv_layer_match" in r},
        "pmx": pmxinfo,
        "mmdtools_crosscheck": xcheck,
        "extras": extras,
        "sec": round(time.time() - t0, 1),
    }
    if args.report and os.path.isfile(args.report):
        rep = json.load(open(args.report, encoding="utf-8"))
        summary["report_claims"] = {"manual": rep.get("manual"), "warnings": rep.get("warnings"),
                                    "excluded": [e.get("object") for e in rep.get("excluded", [])],
                                    "counts": rep.get("counts"), "readback": rep.get("readback")}
        excl = set(summary["report_claims"]["excluded"])
        summary["report_vs_pmx"] = {
            "claimed_excluded_but_found": [n for n in wrongly if n in excl],
            "not_listed_as_excluded_and_found": [n for n in wrongly if n not in excl],
            "counts_match": rep.get("counts", {}).get("vertices") == pmxinfo["vertices"]
                            and rep.get("counts", {}).get("faces") == pmxinfo["faces"],
        }
    out = {"summary": summary, "objects": results}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    s = summary
    print("[eval_theater] %s 期待 %d / OK %d / 欠け %d / 誤って入った %d / 見た目NG %d / format-limit %d / validate問題 %d / MMDTools突合せ不一致 %d / %.1fs" % (
        args.label, s["expected_objects"], s["exported_ok"], len(s["missing"]), len(s["wrongly_included"]),
        len(s["wrong_appearance"]), len(s["format_limit_only"]), len(pmxinfo["validate_problems"]),
        len(xcheck.get("mismatches", [])), s["sec"]))


main()
