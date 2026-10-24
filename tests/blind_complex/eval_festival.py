# -*- coding: utf-8 -*-
"""
eval_festival.py  ―  初見の複雑ステージ「大規模フェス会場」(2,506 オブジェクト・約149万頂点)の変換結果を、
ツールの自己申告(report.json)に頼らず判定する。tests/blind/eval_live.py を土台に、大きさと manifest の形式に合わせて作り直したもの。

使い方（判定したい .blend を開いた Blender の中で動かす。設定を汚さないよう --factory-startup と
BLENDER_USER_RESOURCES/CONFIG/DATAFILES の隔離を付けること）:
    <Blender> -b <festival.blend> --factory-startup --python-exit-code 1 -P eval_festival.py -- \
        --manifest <manifest.json> --pmx <変換した.pmx> --out <判定結果.json> \
        [--report <report.json>] [--label 52] [--mmd-tools <blender_mmd_tools の親フォルダ>] [--baseline]

やること（すべて PMX を自分で読んで確かめる。report.json は「申告との食い違い」を見るためだけに使う）:
  1. PMX を stage2pmx/pmx_reader.py の load・validate で読む。MMD Tools の reader は 40 万頂点を超えるので既定では省略
     (--mmd-tools を渡し、かつソースが揃っているときだけ数の突き合わせをする)。
  2. 正解の形: .blend を Blender に評価させ(depsgraph)、各オブジェクト・各インスタンスのワールド頂点を
     PMX 座標 (x, z, y)*12.5 に直して、PMX の頂点に同じ位置があるか(KD木)を調べる。
     見つかった頂点の境界ボックス中心を manifest の world_bbox_center と比べる。
     さらに manifest の world_bbox の中に PMX の三角形の中心があるかも数える(形を取れない物の単純な位置検査)。
  3. should_export=false の物は、元のメッシュ(位置は matrix_world)が PMX に入っていないことを調べる。
  4. 見た目: 見つかった頂点が属する PMX 材質(割合 10% 以上の候補すべて)の diffuse / alpha / テクスチャを、
     manifest の appearance(sRGB)と比べ、いちばん良い判定を採る(人=服, 木=幹 のように多材質で先頭材質だけが載るため)。
  5. ボーン・モーフ・表示枠の揃い方と、パーツの単位が意味を持っているか(1パーツに頂点の何割が集まっているか)を見る。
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

sys.dont_write_bytecode = True  # outputs 配下に __pycache__ を作らない

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import kdtree  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, "..", "..", "stage2pmx"))
SCALE = 12.5
TOL = 0.02          # PMX 単位(= 1.6mm)
COVER_OK = 0.95
INST_OK = 0.9
HIDDEN_HIT = 0.5
GEOM_TYPES = {"MESH", "CURVE", "FONT", "SURFACE", "META", "CURVES"}
OVERLAP_BY_CONSTRUCTION = {"Trap_Cutter_A", "Trap_Cutter_B"}
RANK = {"ok": 0, "format-limit": 1, "wrong": 2, "gray": 3}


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


_IMG = {}


def image_array(path):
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
# PMX
# ---------------------------------------------------------------------------

def read_pmx(args):
    t0 = time.time()
    reader = load_module("s2p_pmx_reader_eval", os.path.join(PKG, "pmx_reader.py"))
    pf = reader.load(args.pmx)
    problems = reader.validate(args.pmx, stage2pmx=not args.baseline, check_textures=True)
    out = {
        "validate_problems": problems,
        "vertices": int(len(pf.positions)),
        "faces": int(len(pf.faces)),
        "materials": len(pf.materials),
        "textures": len(pf.textures),
        "bones": len(pf.bones),
        "bone_names": [b.name for b in pf.bones],
        "morphs": len(pf.morphs),
        "morph_kinds": dict(collections.Counter(int(m.kind) for m in pf.morphs)),
        "display_frames": [(f.name, f.special, len(f.items)) for f in pf.display_frames],
        "read_sec": round(time.time() - t0, 1),
    }
    tex_missing = [t for t in pf.textures if t and not os.path.isfile(reader.texture_file(args.pmx, t))]
    out["texture_files_missing"] = tex_missing
    bi = np.asarray(pf.bone_indices)
    cnt = np.bincount(bi, minlength=len(pf.bones))
    out["bone_vertex_counts"] = {pf.bones[k].name: int(v) for k, v in enumerate(cnt) if v}
    out["largest_part_vertex_share"] = round(float(cnt.max() / max(1, cnt.sum())), 4)
    out["largest_part_bone"] = pf.bones[int(cnt.argmax())].name
    out["bones_without_vertices"] = [pf.bones[k].name for k in range(1, len(pf.bones)) if cnt[k] == 0]
    # 材質モーフが、そのボーンの頂点を持つ材質を覆っているか(=「消_」でそのパーツが消えるか)
    starts = np.cumsum([0] + [m.face_count for m in pf.materials])
    faces = np.asarray(pf.faces)
    mat_bones = []
    for mi in range(len(pf.materials)):
        f = faces[starts[mi]:starts[mi + 1]]
        mat_bones.append(set(np.unique(bi[f.ravel()]).tolist()) if len(f) else set())
    morph_cover = []
    bone_by_name = {b.name: i for i, b in enumerate(pf.bones)}
    for m in pf.morphs:
        if int(m.kind) != 8:
            continue
        mats = sorted({o.material for o in m.offsets})
        bones = set().union(*[mat_bones[x] for x in mats if 0 <= x < len(mat_bones)]) if mats else set()
        hides = all(abs(o.diffuse[3]) < 1e-6 and o.operation == 0 for o in m.offsets)
        morph_cover.append({"morph": m.name, "materials": len(mats), "bones": sorted(pf.bones[b].name for b in bones)[:5],
                            "n_bones": len(bones), "alpha_zero": hides})
    out["material_morphs"] = morph_cover
    out["materials_shared_between_parts"] = sum(1 for s in mat_bones if len(s) > 1)
    out["frames_items_total"] = sum(len(f.items) for f in pf.display_frames)
    out["frame_bones_listed"] = sum(1 for f in pf.display_frames for k, _ in f.items if k == 0)
    out["frame_morphs_listed"] = sum(1 for f in pf.display_frames for k, _ in f.items if k == 1)
    return reader, pf, out


def mmdtools_note(args, nverts):
    if os.environ.get("S2P_NO_ORACLE") == "1":
        return {"available": False, "note": "S2P_NO_ORACLE=1(MMD Tools との突き合わせは未実施)"}
    p = os.path.join(args.mmd_tools or "", "mmd_tools", "core", "pmx", "__init__.py")
    if not args.mmd_tools or not os.path.isfile(p):
        return {"available": False, "note": "MMD Tools のソース(%s)が無いので未実施" % p}
    if nverts > 400000:
        return {"available": False, "note": "頂点 %d > 40万のため省略(許可された省略)" % nverts}
    return {"available": False, "note": "未実装(小さい PMX 用)"}


# ---------------------------------------------------------------------------
# 正解の形
# ---------------------------------------------------------------------------

def eval_mesh_local(ob_eval):
    try:
        me = ob_eval.to_mesh()
    except Exception:
        return np.zeros((0, 3)), 0
    try:
        n = len(me.vertices)
        co = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        npoly = len(me.polygons)
    finally:
        ob_eval.to_mesh_clear()
    return co.reshape(-1, 3), npoly


def gather_geometry():
    dg = bpy.context.evaluated_depsgraph_get()
    geo = collections.defaultdict(list)
    cache = {}
    for inst in dg.object_instances:
        ob = inst.object
        if ob.type not in GEOM_TYPES:
            continue
        if inst.is_instance:
            owner = inst.parent.original.name if inst.parent else ob.original.name
        else:
            owner = ob.original.name
        src = ob.original.name if ob.original else ob.name
        is_inst = bool(inst.is_instance and src != owner)
        key = (src, ob.data.name if ob.data else "", is_inst, ob.type)
        if is_inst and key in cache:
            loc, npoly = cache[key]
        else:
            loc, npoly = eval_mesh_local(ob)
            if is_inst:
                cache[key] = (loc, npoly)
        if len(loc) == 0 or npoly == 0:
            continue
        M = np.array(inst.matrix_world, dtype=np.float64)
        w = loc @ M[:3, :3].T + M[:3, 3]
        geo[owner].append({"src": src, "inst": is_inst, "verts": w, "polys": npoly})
    return geo


def hidden_world_verts(ob):
    if ob is None or ob.type != "MESH" or len(ob.data.polygons) == 0:
        return None
    me = ob.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    M = np.array(ob.matrix_world, dtype=np.float64)
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


# ---------------------------------------------------------------------------
# 照合
# ---------------------------------------------------------------------------

class Matcher:
    def __init__(self, pf):
        self.pf = pf
        P = np.asarray(pf.positions, dtype=np.float64)
        self.P = P
        self.kd = kdtree.KDTree(len(P))
        for i, p in enumerate(P.tolist()):
            self.kd.insert(p, i)
        self.kd.balance()
        self.faces = np.asarray(pf.faces, dtype=np.int64)
        self.starts = np.cumsum([0] + [m.face_count for m in pf.materials])
        vm = np.full(len(P), -1, dtype=np.int64)
        for mi in range(len(pf.materials)):
            vm[self.faces[self.starts[mi]:self.starts[mi + 1]].ravel()] = mi
        self.vmat = vm
        self.tri_c = from_pmx(P[self.faces].mean(axis=1))   # 三角形の中心(ワールド座標)
        self.mask = np.zeros(len(P), dtype=bool)

    def match(self, world):
        Q = to_pmx(world).tolist()
        fr = self.kd.find_range
        return [[i for _, i, _ in fr(q, TOL)] for q in Q]

    def faces_in(self, vset, mat):
        f = self.faces[self.starts[mat]:self.starts[mat + 1]]
        if not vset or len(f) == 0:
            return f[:0]
        idx = np.fromiter(vset, dtype=np.int64)
        self.mask[idx] = True
        inside = self.mask[f].all(axis=1)
        self.mask[idx] = False
        return f[inside]


def coverage(hits):
    return (sum(1 for h in hits if h) / len(hits)) if hits else 0.0


def material_vote(matcher, hits):
    c = collections.Counter()
    for h in hits:
        for m in {int(matcher.vmat[i]) for i in h}:
            c[m] += 1
    n = max(1, len(hits))
    return [(m, k / n) for m, k in c.most_common()]


class Appearance:
    def __init__(self, reader, pf, args, blend_dir):
        self.reader, self.pf, self.args, self.blend_dir = reader, pf, args, blend_dir

    def tex_path(self, mat):
        m = self.pf.materials[mat]
        if m.texture < 0 or m.texture >= len(self.pf.textures):
            return None
        return self.reader.texture_file(self.args.pmx, self.pf.textures[m.texture])

    def texture_stats(self, matcher, mat, vset):
        p = self.tex_path(mat)
        if not p:
            return None
        arr = image_array(p)
        if arr is None:
            return {"missing": p}
        f = matcher.faces_in(vset, mat)
        uv = np.asarray(self.pf.uvs, dtype=np.float64)
        if len(f) == 0:
            pts = uv[list(vset)] if vset else uv[:1]
        else:
            if len(f) > 20000:
                f = f[np.linspace(0, len(f) - 1, 20000).astype(int)]
            cen = uv[f].mean(axis=1)
            pts = np.concatenate([cen, (uv[f] * 0.8 + cen[:, None, :] * 0.2).reshape(-1, 2)])
        px = sample(arr, pts)
        uvs_used = uv[list(vset)] if vset else uv[:1]
        return {"file": os.path.basename(p), "mean": px[:, :3].mean(axis=0).tolist(), "mode": mode_color(px).tolist(),
                "palette": [c.tolist() for c in palette(px)], "alpha_transparent_frac": float((arr[..., 3] < 0.5).mean()),
                "std": float(px[:, :3].std()), "size": list(arr.shape[1::-1]),
                "uv_spread": float(np.ptp(uvs_used, axis=0).max()) if len(uvs_used) else 0.0}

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
            src = os.path.join(self.blend_dir, "textures", app["image"])
            if not ts or "mean" not in ts:
                return "wrong", dict(d, why="テクスチャが無い(画像が貼られていない)")
            a = image_array(self.tex_path(mat))
            b = image_array(src)
            if b is None:
                return "wrong", dict(d, why="元画像が無い %s" % src)
            if a.shape != b.shape:
                return "wrong", dict(d, why="画像サイズが違う %s vs %s" % (a.shape, b.shape))
            mad = float(np.abs(a[..., :3] - b[..., :3]).mean())
            d["pixel_mean_abs_diff_vs_source"] = round(mad, 5)
            if mad > 2 / 255:
                verdict = "wrong"
                notes.append("元画像と中身が違う")
            if np.abs(diff - 1).max() > 0.05:
                notes.append("diffuse が白でない")
            if t == "alpha_image" and ts["alpha_transparent_frac"] < 0.05:
                verdict = "wrong"
                notes.append("画像に透明部分が無い")
            if ts.get("uv_spread", 1) < 1e-4:
                notes.append("UV が1点に潰れている(元 .blend に UV が無い→Blender でも単色に見える)")
        elif t == "procedural":
            target = np.array(app["dominant_rgb"])
            if eff_mean is None:
                cand = lin_to_srgb(diff)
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
            srgb = np.array(app["rgb"])
            lin = srgb_to_lin(srgb)
            if eff_mean is not None:
                e = min(cdist(eff_mean, srgb), cdist(eff_mode, srgb))
                d["encoding"] = "texture(sRGB)"
            else:
                e_l, e_s = cdist(diff, lin), cdist(diff, srgb)
                d["encoding"] = "diffuse=linear" if e_l < e_s else "diffuse=sRGB"
                e = e_s           # MMD は色管理をしないので sRGB と比べる
                d["linear_err"] = round(e_l, 3)
            d["color_err"] = round(e, 3)
            if e > 0.08:
                verdict = "wrong"
                notes.append("色が違う(sRGB 差 %.2f)" % e)
            if t == "emission" and verdict == "ok":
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
        if (m.texture < 0 and np.ptp(m.diffuse[:3]) < 0.01 and abs(m.diffuse[0] - 0.8) < 0.05
                and t in ("image", "alpha_image", "procedural")):
            verdict = "gray"
        if m.name.startswith("(材質なし)"):
            verdict = "gray"
            notes.append("材質なし")
        if notes:
            d["notes"] = notes
        return verdict, d

    def judge_best(self, app, matcher, vote, vset):
        best = None
        cands = [m for m, f in vote if m >= 0 and f >= 0.1] or [vote[0][0]]
        for mi in cands[:4]:
            vm = {i for i in vset if matcher.vmat[i] == mi}
            v, d = self.judge(app, matcher, mi, vm)
            if best is None or RANK[v] < RANK[best[0]]:
                best = (v, d)
        return best


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------

def bbox_tri_count(matcher, row, pad=0.05):
    c = np.array(row["world_bbox_center"])
    s = np.array(row["world_bbox_size"]) / 2 + pad
    inside = np.all(np.abs(matcher.tri_c - c) <= s, axis=1)
    return int(inside.sum())


def main():
    args = parse_args()
    t0 = time.time()
    man = json.load(open(args.manifest, encoding="utf-8"))
    blend_dir = os.path.dirname(os.path.abspath(args.manifest))
    reader, pf, pmxinfo = read_pmx(args)
    print("[eval_festival] PMX 読み込み %.1fs" % (time.time() - t0))
    xcheck = mmdtools_note(args, pmxinfo["vertices"])
    matcher = Matcher(pf)
    print("[eval_festival] KD木 %.1fs" % (time.time() - t0))
    appr = Appearance(reader, pf, args, blend_dir)
    geo = gather_geometry()
    print("[eval_festival] 評価 %.1fs (持ち主 %d)" % (time.time() - t0, len(geo)))
    rows = {o["name"]: o for o in man["objects"]}
    results = []
    found_vertices = np.zeros(len(pf.positions), dtype=bool)

    for o in man["objects"]:
        name = o["name"]
        r = {"name": name, "type": o["type"], "should_export": o["should_export"]}
        if not o["should_export"]:
            ob = bpy.data.objects.get(name) if not o.get("virtual") else None
            w = hidden_world_verts(ob)
            if w is not None and len(w):
                hits = matcher.match(w)
                cov = coverage(hits)
                vote = material_vote(matcher, hits)
                r["coverage"] = round(cov, 3)
                r["materials"] = [(pf.materials[m].name if m >= 0 else None, round(f, 2)) for m, f in vote[:3]]
                own = [ms.name for ms in ob.data.materials if ms]
                r["wrongly_included"] = bool(cov >= HIDDEN_HIT and (not own or any(
                    pf.materials[m].name.split(".")[0] in own for m, f in vote if m >= 0 and f >= HIDDEN_HIT)))
                if name in OVERLAP_BY_CONSTRUCTION and r["wrongly_included"]:
                    # Boolean の切り抜き用の箱は、頂点が(切られる側の)MS_Deck の穴の底の頂点と同じ位置にある。形の一致は誤検出
                    r["wrongly_included"] = False
                    r["note"] = "Boolean の切り抜き用の箱。頂点が MS_Deck の穴の底と重なっているだけ(材質は MS_Deck のもの: %s)" % r["materials"][:2]
            else:
                r["wrongly_included"] = False
                r["note"] = "形が無い/評価対象外"
                if o["type"] in GEOM_TYPES and o.get("approx_vertex_count", 0) > 0:
                    # 形のある非メッシュ(カーブ等)は、bbox 内の三角形で見る(参考)
                    r["tris_in_bbox"] = bbox_tri_count(matcher, o, pad=0.0)
            results.append(r)
            continue

        owner = o.get("owner") if o.get("virtual") else name
        entries = geo.get(owner, [])
        own = [e for e in entries if not e["inst"]] if not o.get("virtual") else []
        inst = [e for e in entries if e["inst"]]
        if not o.get("virtual") and any(rr.get("virtual") and rr.get("owner") == name for rr in man["objects"]):
            inst = []    # 発生元の行は自分の形だけ
        groups = []
        if own and o.get("approx_vertex_count", 0) > 0:
            groups.append(("own", own, o.get("appearance", {})))
        by_src = collections.defaultdict(list)
        for e in inst:
            by_src[e["src"]].append(e)
        for src, es in sorted(by_src.items()):
            srow = rows.get(src)
            app = srow.get("appearance") if srow else None
            if not app or app.get("type") in (None, "none"):
                # リンクした複製の元(コレクションの中身)は manifest に行が無いので、行に載せた『元オブジェクトごとの見た目』を使う
                app = (o.get("appearance_by_source") or {}).get(src)
            if not app or app.get("type") in (None, "none"):
                app = o.get("appearance") if o.get("virtual") or len(by_src) == 1 else None
            groups.append(("inst:" + src, es, app))
        gres = []
        idx_all = set()
        own_idx = set()
        ok = True
        if o["type"] == "CURVES" and not groups:
            # ヘアカーブ(新しいヘア): Blender の評価後のメッシュが無い(depsgraph が CURVES の to_mesh を出さない)ので、
            # manifest の bbox の中に毛の三角形があるか(毛1本につき1つ以上)で見る。毛の材質の頂点は『正解に当たった頂点』として数える
            ob_c = bpy.data.objects.get(name)
            n_str = len(ob_c.data.curves) if (ob_c is not None and ob_c.type == "CURVES") else 0
            fmat = np.repeat(np.arange(len(pf.materials)), np.diff(matcher.starts))
            cc = np.array(o["world_bbox_center"])
            sz = np.array(o["world_bbox_size"]) / 2 + 0.05
            inside = np.all(np.abs(matcher.tri_c - cc) <= sz, axis=1)
            cnt = collections.Counter(int(x) for x in fmat[inside])
            tot = int(inside.sum())
            main_mats = [m_ for m_, n_ in cnt.items() if n_ >= 0.3 * max(1, tot)]
            sel = inside & np.isin(fmat, main_mats)
            g = {"group": "curves_region", "count_expected": n_str, "count_found": int(sel.sum()),
                 "coverage": round(min(1.0, sel.sum() / float(max(1, n_str))), 3),
                 "materials": [(pf.materials[m_].name, cnt[m_]) for m_ in main_mats]}
            g["present"] = bool(n_str > 0 and sel.sum() >= n_str)
            if not g["present"]:
                ok = False
            idx_all |= {int(v) for v in np.unique(matcher.faces[sel])}
            gres.append(g)
        for gname, es, app in groups:
            g = {"group": gname, "count_expected": len(es)}
            present = 0
            hits_all = []
            for e in es:
                h = matcher.match(e["verts"])
                if coverage(h) >= (COVER_OK if gname == "own" else INST_OK):
                    present += 1
                hits_all.extend(h)
            cov = coverage(hits_all)
            g["coverage"] = round(cov, 4)
            g["count_found"] = present
            vote = material_vote(matcher, hits_all)
            g["materials"] = [(pf.materials[m].name if m >= 0 else None, round(f, 3)) for m, f in vote[:3]]
            vset = {i for h in hits_all for i in h}
            idx_all |= vset
            if gname == "own":
                own_idx |= vset
            need = len(es) if gname == "own" else math.ceil(len(es) * 0.98)
            g["present"] = present >= need
            if not g["present"]:
                ok = False
            if app and app.get("type") not in (None, "none") and vote:
                v, detail = appr.judge_best(app, matcher, vote, vset)
                g["appearance_expected"] = app
                g["appearance_verdict"] = v
                g["appearance_detail"] = detail
                if v in ("wrong", "gray"):
                    ok = False
            gres.append(g)
        if not groups and not gres:
            r["note"] = "比べる形が無い(評価結果に面が無い)"
            ok = False
        r["groups"] = gres
        if idx_all:
            found_vertices[np.fromiter(idx_all, dtype=np.int64)] = True
            idx = own_idx if (own_idx and not inst) else idx_all
            pts = from_pmx(matcher.P[np.fromiter(idx, dtype=np.int64)])
            cen = (pts.min(axis=0) + pts.max(axis=0)) / 2
            dc = float(np.linalg.norm(cen - np.array(o["world_bbox_center"])))
            r["pmx_bbox_center_world"] = [round(x, 3) for x in cen]
            r["center_dist_vs_manifest"] = round(dc, 3)
            if dc > 0.05:
                r["center_note"] = "manifest の中心と 5cm 以上ずれる"
        r["tris_in_bbox"] = bbox_tri_count(matcher, o)
        r["own_vertices_blender"] = sum(len(e["verts"]) for e in own)
        r["instances_blender"] = sum(len(g[1]) for g in groups if g[0] != "own")
        r["exported_ok"] = ok
        results.append(r)

    exp = [r for r in results if r["should_export"]]
    hid = [r for r in results if not r["should_export"]]
    wrong_app, format_limit, missing, center_off = [], [], [], []
    for r in exp:
        gs = r.get("groups", [])
        if not gs:
            missing.append(r["name"] + "(形なし: PMX の bbox 内三角形 %d)" % r["tris_in_bbox"])
        for g in gs:
            v = g.get("appearance_verdict")
            if v in ("wrong", "gray"):
                wrong_app.append("%s[%s]: %s %s" % (r["name"], g["group"], v, g["appearance_detail"].get("notes", g["appearance_detail"].get("why", ""))))
            elif v == "format-limit":
                format_limit.append("%s[%s]" % (r["name"], g["group"]))
            if not g["present"]:
                missing.append("%s[%s] %d/%d cov=%.3f" % (r["name"], g["group"], g["count_found"], g["count_expected"], g["coverage"]))
        if r.get("center_note"):
            center_off.append("%s %.3fm" % (r["name"], r["center_dist_vs_manifest"]))
    wrongly = [r["name"] for r in hid if r.get("wrongly_included")]
    stray = np.flatnonzero(~found_vertices)
    stray_mats = collections.Counter(int(matcher.vmat[i]) for i in stray)
    gray_mats = [m.name for m in pf.materials
                 if (m.texture < 0 and np.ptp(m.diffuse[:3]) < 0.01 and abs(m.diffuse[0] - 0.8) < 0.05) or m.name.startswith("(材質なし)")]
    no_uv_image = sorted({r["name"] for r in exp for g in r.get("groups", [])
                          if "UV が1点" in str(g.get("appearance_detail", {}).get("notes", ""))})
    summary = {
        "label": args.label, "pmx": args.pmx, "blender": bpy.app.version_string,
        "expected_objects": len(exp),
        "exported_ok": sum(1 for r in exp if r.get("exported_ok")),
        "missing": missing,
        "wrongly_included": wrongly,
        "wrong_appearance": wrong_app,
        "format_limit_only": len(format_limit),
        "center_off_over_5cm": center_off,
        "image_objects_with_collapsed_uv": no_uv_image,
        "stray_vertices": int(len(stray)),
        "stray_by_material": {(pf.materials[k].name if k >= 0 else "none"): v for k, v in stray_mats.most_common(10)},
        "default_gray_materials": gray_mats,
        "pmx": pmxinfo,
        "mmdtools_crosscheck": xcheck,
        "sec": round(time.time() - t0, 1),
    }
    if args.report and os.path.isfile(args.report):
        rep = json.load(open(args.report, encoding="utf-8"))
        excl = {e.get("object"): e.get("reason") for e in rep.get("excluded", [])}
        summary["report_claims"] = {"manual": rep.get("manual"), "n_warnings": len(rep.get("warnings", [])),
                                    "counts": rep.get("counts"), "readback": rep.get("readback"), "parts": len(rep.get("parts", []))}
        summary["report_vs_truth"] = {
            "should_export_but_listed_excluded": {r["name"]: excl[r["name"]] for r in exp if r["name"] in excl},
            "wrongly_included_and_claimed_excluded": [n for n in wrongly if n in excl],
            "counts_match": rep.get("counts", {}).get("vertices") == pmxinfo["vertices"]
                            and rep.get("counts", {}).get("faces") == pmxinfo["faces"],
        }
    out = {"summary": summary, "objects": results}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    s = summary
    print("[eval_festival] %s 期待 %d / OK %d / 欠け %d / 誤って入った %d / 見た目NG %d / format-limit %d / validate問題 %d / 最大パーツ %.1f%% / %.1fs" % (
        args.label, s["expected_objects"], s["exported_ok"], len(s["missing"]), len(s["wrongly_included"]),
        len(s["wrong_appearance"]), s["format_limit_only"], len(pmxinfo["validate_problems"]),
        pmxinfo["largest_part_vertex_share"] * 100, s["sec"]))


main()
