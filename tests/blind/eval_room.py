# -*- coding: utf-8 -*-
"""
eval_room.py - 初見ステージ「教室 (room)」の変換結果を、report.json の自己申告に頼らず判定する。

Blender の中で動かす (画像を読むのに bpy を使う。設定を汚さないよう --factory-startup と
BLENDER_USER_* の隔離を付けること):

  <Blender> -b --factory-startup --python-exit-code 1 -P eval_room.py -- \
      --manifest <manifest.json> --pmx <room.pmx> [--report <report.json>] \
      --blend-dir <room.blend のあるフォルダ> --out <結果.json> [--label 名前] [--generic]

  --generic : stage2pmx 以外が書いた PMX (MMD Tools のベースライン等) を判定するとき。
              pmx_reader.validate を stage2pmx=False で呼び、ボーン/モーフ/表示枠の
              stage2pmx 固有の約束は「参考」扱いにする。

判定の中身:
  1. PMX を stage2pmx/pmx_reader.load・validate で読み、さらに MMD Tools の reader
     (mmd_tools/core/pmx/__init__.py をファイルから直接読み込む。答え合わせ専用) でも読み、
     頂点数・面数・材質・テクスチャ・座標・材質色が両者で一致するかを確かめる。
  2. 三角形を「材質ごと・位置でつながった塊 (連結成分)」に分け、各塊を同じ材質を持つ
     manifest のオブジェクトのうち、中心 (world_bbox_center を PMX 座標 (x, z, y)*12.5 に直したもの)
     が一番近いものに割り当てる。should_export=false のオブジェクトも割り当て先に入れるので、
     出てはいけない物が入っていればそこに塊が付く。
     各オブジェクトについて: 塊が付いたか / 付いた塊の外接箱の中心が manifest の中心と合うか /
     付いた塊の頂点位置 (重複を除く) の数が approx_vertex_count とおおよそ合うか。
     コレクションインスタンスの Empty は「どのオブジェクトの材質でもない材質」と
     「インスタンス元 (除外コレクション内) の材質」の塊を受け取れる。
  3. 見た目: image は使われているテクスチャの画素が reference_textures/ (リンク元は textures/) の
     元画像と同じか (画素の平均差・画素ハッシュ)。ベイクされた場合は平均色を比べる。
     procedural はベイク画像の平均色と dominant_rgb、color/emission は diffuse と rgb (sRGB)、
     transparent は diffuse のアルファ、alpha_image はテクスチャに透明画素があるか。
     color/emission は「sRGB として近い」か「線形値 (素通し) として近い」かも記録する。
  4. 面の向き: 三角形の巻き順から出した法線と、頂点法線の向きが揃っているか (負のスケール対策の確認)。
  5. validate の問題数、テクスチャファイルの実在、ボーン・モーフ・表示枠。
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time

import numpy as np

try:
    import bpy  # noqa: F401
except ImportError:
    bpy = None

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, "..", "..", "stage2pmx"))
_SCRATCH = os.environ.get("S2P_SCRATCH") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "s2p_scratch")
MMD_TOOLS_DIR = os.environ.get("S2P_MMD_TOOLS_PATH") or os.path.join(_SCRATCH, "blender_mmd_tools")
SCALE = 12.5


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sys.dont_write_bytecode = True
pmx_model = _load_module("pmx_model", os.path.join(PKG, "pmx_model.py"))
# pmx_reader は i18n(英語既定の文章)を使う。パッケージ外から単体で読むときは、同じフォルダの i18n_ja / i18n を先に同じ名前で読んでおく
_load_module("i18n_ja", os.path.join(PKG, "i18n_ja.py"))
_load_module("i18n", os.path.join(PKG, "i18n.py"))
pmx_reader = _load_module("s2p_pmx_reader", os.path.join(PKG, "pmx_reader.py"))
# 答え合わせ(MMD Tools の reader)。ソースが無いまま回すときだけ S2P_NO_ORACLE=1(その場合、MMD Tools との突き合わせは未実施として記録する)
NO_ORACLE = os.environ.get("S2P_NO_ORACLE") == "1"
mmd_pmx = None if NO_ORACLE else _load_module("mmdtools_pmx_reader", os.path.join(MMD_TOOLS_DIR, "mmd_tools", "core", "pmx", "__init__.py"))


def srgb_to_lin(c):
    c = float(c)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def to_pmx(p):
    return np.array([p[0], p[2], p[1]], dtype=np.float64) * SCALE


def base_name(n):
    return re.sub(r"\.\d{3}$", "", n)


# ---------------------------------------------------------------------------
# 画像
# ---------------------------------------------------------------------------
_img_cache = {}


def read_image(path):
    """(H, W, 4) float32 0..1 (PNG の保存値そのまま = sRGB) を返す。"""
    path = os.path.abspath(path)
    if path in _img_cache:
        return _img_cache[path]
    arr = None
    if bpy is not None and os.path.isfile(path):
        img = bpy.data.images.load(path, check_existing=False)
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        arr = buf.reshape(h, w, 4)
        bpy.data.images.remove(img)
    _img_cache[path] = arr
    return arr


def img_hash(arr):
    return hashlib.sha256(np.round(arr * 255).astype(np.uint8).tobytes()).hexdigest()[:16]


def uv_sampled_mean(arr, P, UV, F, tris, n=20000, seed=1):
    """三角形 tris の表面を面積で重み付けしてランダムに n 点取り、テクスチャ arr (行0=下) を
    REPEAT で引いた平均色 (sRGB の保存値) を返す。PMX の UV は (u, 1-v) なので行 = (1-v')*H。"""
    if arr is None or len(tris) == 0:
        return None
    rng = np.random.default_rng(seed)
    t = P[F[tris]]
    area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    if area.sum() <= 0:
        return None
    pick = rng.choice(len(tris), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s1 = np.sqrt(r1)
    b0, b1, b2 = 1 - s1, s1 * (1 - r2), s1 * r2
    uvt = UV[F[tris[pick]]]
    uv = uvt[:, 0] * b0[:, None] + uvt[:, 1] * b1[:, None] + uvt[:, 2] * b2[:, None]
    h, w = arr.shape[:2]
    x = np.floor(np.mod(uv[:, 0], 1.0) * w).astype(int) % w
    y = np.floor(np.mod(1.0 - uv[:, 1], 1.0) * h).astype(int) % h
    px = arr[y, x]
    return px[:, :3].mean(0), float((px[:, 3] < 0.5).mean())


# ---------------------------------------------------------------------------
# 連結成分
# ---------------------------------------------------------------------------
def components(faces, qid):
    """faces (k,3) の三角形を、量子化した頂点位置 qid でつながった塊に分ける。各三角形のラベルを返す。"""
    k = len(faces)
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    uq, inv = np.unique(qid[faces].ravel(), return_inverse=True)
    inv = inv.reshape(k, 3)
    p = list(range(len(uq)))

    def f(a):
        r = a
        while p[r] != r:
            r = p[r]
        while p[a] != r:
            p[a], a = r, p[a]
        return r

    for x, y, z in zip(inv[:, 0].tolist(), inv[:, 1].tolist(), inv[:, 2].tolist()):
        rx = f(x)
        ry = f(y)
        if ry != rx:
            p[ry] = rx
        rz = f(z)
        if rz != rx:
            p[rz] = rx
    roots = np.array([f(i) for i in range(len(uq))])
    _, lab = np.unique(roots[inv[:, 0]], return_inverse=True)
    return lab.ravel()


# ---------------------------------------------------------------------------
def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pmx", required=True)
    ap.add_argument("--report", default=None)
    ap.add_argument("--blend-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--generic", action="store_true")
    a = ap.parse_args(argv)

    t0 = time.time()
    man = json.load(open(a.manifest, encoding="utf-8"))
    objs = man["objects"]
    res = {"label": a.label, "pmx": a.pmx, "checks": {}, "objects": {}, "excluded": {}, "materials": []}

    # ---- 1. 2 つの reader で読む ----
    pf = pmx_reader.load(a.pmx)
    problems = pmx_reader.validate(a.pmx, stage2pmx=not a.generic, check_textures=True)
    problems_generic = problems if a.generic else pmx_reader.validate(a.pmx, stage2pmx=False, check_textures=True)
    P = np.asarray(pf.positions, dtype=np.float64)
    N = np.asarray(pf.normals, dtype=np.float64)
    UV = np.asarray(pf.uvs, dtype=np.float64)
    F = np.asarray(pf.faces, dtype=np.int64)
    s2_tex = [pmx_reader.texture_file(a.pmx, t) for t in pf.textures]
    if mmd_pmx is None:
        same = face_same = mat_same = tex_same = None
        pos_diff = None
        res["checks"]["reader_cross"] = {"skipped": "S2P_NO_ORACLE=1(MMD Tools との突き合わせは未実施)"}
    else:
        mm = mmd_pmx.load(a.pmx)
        mmP = np.array([v.co for v in mm.vertices], dtype=np.float64)
        mmF = np.array([(f[2], f[1], f[0]) for f in mm.faces], dtype=np.int64)  # MMD Tools は読み込み時に反転する
        mm_tex = [os.path.normpath(t.path) for t in mm.textures]
        cross = {
            "vertices": [len(P), len(mmP)],
            "faces": [len(F), len(mmF)],
            "materials": [len(pf.materials), len(mm.materials)],
            "textures": [len(pf.textures), len(mm.textures)],
            "bones": [len(pf.bones), len(mm.bones)],
            "morphs": [len(pf.morphs), len(mm.morphs)],
            "display_frames": [len(pf.display_frames), len(mm.display)],
        }
        same = all(x == y for x, y in cross.values())
        pos_diff = float(np.abs(P - mmP).max()) if same and len(P) else None
        face_same = bool(same and np.array_equal(F, mmF))
        mat_same = same and all(
            np.allclose(m1.diffuse, m2.diffuse, atol=1e-6) and m1.texture == m2.texture and m1.face_count * 3 == m2.vertex_count
            for m1, m2 in zip(pf.materials, mm.materials))
        tex_same = same and all(os.path.normpath(x) == y for x, y in zip(s2_tex, mm_tex))
        res["checks"]["reader_cross"] = {"counts": cross, "counts_equal": same, "max_pos_diff": pos_diff,
                                         "faces_equal": face_same, "materials_equal": bool(mat_same),
                                         "texture_paths_equal": bool(tex_same)}
    res["checks"]["validate_problems"] = problems
    res["checks"]["validate_generic_problems"] = problems_generic
    missing_tex = [t for t, p in zip(pf.textures, s2_tex) if not os.path.isfile(p) or os.path.getsize(p) == 0]
    res["checks"]["textures_missing_files"] = missing_tex

    # ---- ボーン・モーフ・表示枠 ----
    frames = pf.display_frames
    reg_b = {i for fr in frames for k, i in fr.items if k == 0}
    reg_m = {i for fr in frames for k, i in fr.items if k == 1}
    hide_morphs = [m.name for m in pf.morphs if m.name.startswith("消_")]
    res["checks"]["rig"] = {
        "bones": len(pf.bones), "morphs": len(pf.morphs), "hide_morphs": len(hide_morphs),
        "frames": [(fr.name, len(fr.items), bool(fr.special)) for fr in frames],
        "bones_unregistered": [b.name for i, b in enumerate(pf.bones) if i not in reg_b],
        "morphs_unregistered": [m.name for i, m in enumerate(pf.morphs) if i not in reg_m],
        "root_frame_ok": bool(len(frames) >= 2 and frames[0].name == "Root" and frames[1].name == "表情"),
        "weight_bones_used": sorted(set(int(x) for x in np.unique(pf.bone_indices))) if len(P) else [],
    }
    # 非表示モーフが材質を 0 にするもので、全材質がどれかのモーフに入っているか
    covered = set()
    for m in pf.morphs:
        for off in m.offsets:
            if off.material >= 0 and off.operation == 0 and abs(off.diffuse[3]) < 1e-6:
                covered.add(off.material)
    res["checks"]["rig"]["materials_covered_by_hide_morphs"] = [len(covered), len(pf.materials)]
    # 各ボーンが実際に頂点を持つか
    bi = np.asarray(pf.bone_indices) if len(P) else np.zeros(0, int)
    res["checks"]["rig"]["bone_vertex_counts"] = {pf.bones[i].name: int((bi == i).sum()) for i in range(len(pf.bones))}

    # ---- 2. 三角形 → 材質ごとの塊 ----
    mat_of_tri = np.repeat(np.arange(len(pf.materials)), [m.face_count for m in pf.materials])
    qstep = 0.0005 * SCALE
    qkey = np.round(P / qstep).astype(np.int64)
    _, qid = np.unique(qkey, axis=0, return_inverse=True)
    qid = qid.ravel()
    # 材質名 → manifest で出るはずのオブジェクトの中心 (くっついて置かれた別オブジェクトの塊を分けるのに使う)
    exp_centers_by_mat = {}
    for o in objs:
        if o["should_export"]:
            for mt in o.get("materials") or []:
                exp_centers_by_mat.setdefault(mt, []).append(to_pmx(o["world_bbox_center"]))

    def split_into(tri_idx, key, mi, out, allow_split):
        lab = components(F[tri_idx], key)
        order = np.argsort(lab, kind="stable")
        bounds = np.searchsorted(lab[order], np.arange(lab.max() + 2))
        for c in range(lab.max() + 1):
            t = tri_idx[order[bounds[c]:bounds[c + 1]]]
            vs = np.unique(F[t].ravel())
            lo, hi = P[vs].min(0), P[vs].max(0)
            ctrs = exp_centers_by_mat.get(base_name(mat_names[mi]), [])
            inside = sum(1 for e in ctrs if np.all(e >= lo - 1e-3) and np.all(e <= hi + 1e-3))
            if allow_split and inside >= 2:
                # 位置でつながった塊の中に、出るはずのオブジェクトの中心が 2 つ以上ある (接して置かれた家具など)
                # → PMX の頂点番号のつながりで分け直す
                split_into(t, np.arange(len(P)), mi, out, False)
                continue
            out.append({"mat": mi, "tris": t, "verts": vs, "lo": lo, "hi": hi, "center": (lo + hi) / 2,
                        "uniq": len(np.unique(qid[vs]))})

    mat_names = [m.name for m in pf.materials]
    comps = []  # dict(mat, tris)
    for mi in range(len(pf.materials)):
        tri_idx = np.nonzero(mat_of_tri == mi)[0]
        if len(tri_idx) == 0:
            continue
        split_into(tri_idx, qid, mi, comps, True)
    res["checks"]["components"] = len(comps)

    # 材質 → 割り当て先候補
    owners_by_mat = {}
    all_manifest_mats = set()
    for o in objs:
        for mt in o.get("materials") or []:
            all_manifest_mats.add(mt)
            owners_by_mat.setdefault(mt, set()).add(o["name"])
    src_mats = set()
    for o in objs:
        if not o["should_export"] and "インスタンスの元" in (o.get("technique", "") + o.get("why", "")):
            src_mats.update(o.get("materials") or [])
    inst_objs = [o["name"] for o in objs if o.get("instances")]
    byname = {o["name"]: o for o in objs}
    centers = {o["name"]: to_pmx(o["world_bbox_center"]) for o in objs}

    assigned = {o["name"]: [] for o in objs}
    unowned = []
    for ci, c in enumerate(comps):
        bn = base_name(mat_names[c["mat"]])
        # MMD Tools は材質名を変えない。stage2pmx は重複時に .001 を付ける
        cand = set(owners_by_mat.get(bn, set()))
        if bn not in all_manifest_mats or bn in src_mats:
            cand.update(inst_objs)
        cand = [n for n in cand if byname[n]["type"] not in ("LIGHT", "CAMERA", "ARMATURE")]
        if not cand:
            unowned.append({"material": mat_names[c["mat"]], "center_m": (c["center"] / SCALE)[[0, 2, 1]].round(3).tolist(),
                            "tris": int(len(c["tris"]))})
            continue
        best = min(cand, key=lambda n: float(np.linalg.norm(centers[n] - c["center"])))
        assigned[best].append(ci)
    res["checks"]["unowned_components"] = unowned

    # 面の向き: 巻き順の法線と頂点法線
    tri = P[F]
    gn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    vn = N[F].sum(1)
    dots = np.einsum("ij,ij->i", gn, vn)
    area = np.linalg.norm(gn, axis=1)
    valid = area > 1e-9
    sign_all = np.sign(dots[valid]).sum()
    convention = 1.0 if sign_all >= 0 else -1.0
    agree = (np.sign(dots) == convention) | ~valid

    # ---- 3. オブジェクトごとの判定 ----
    ref_dir = os.path.join(a.blend_dir, "reference_textures")
    lib_dir = os.path.join(a.blend_dir, "textures")

    def ref_image_path(name):
        for d in (ref_dir, lib_dir):
            p = os.path.join(d, name)
            if os.path.isfile(p):
                return p
        return None

    def tex_of(mi):
        t = pf.materials[mi].texture
        if t is None or t < 0 or t >= len(pf.textures):
            return None
        return pmx_reader.texture_file(a.pmx, pf.textures[t])

    def judge_appearance(o, cis):
        ap = o["appearance"]
        typ = ap.get("type")
        mats = sorted({comps[c]["mat"] for c in cis}, key=lambda m: -sum(len(comps[c]["tris"]) for c in cis if comps[c]["mat"] == m))
        out = {"type": typ, "pmx_materials": [mat_names[m] for m in mats]}
        if not mats:
            return False, out
        want_mats = [base_name(x) for x in (o.get("materials") or [])]
        primary = None
        if typ in ("image", "alpha_image"):
            for m in mats:
                tp = tex_of(m)
                if tp and os.path.basename(tp) == ap["image"]:
                    primary = m
                    break
            if primary is None:  # ベイク・別名
                for m in mats:
                    if want_mats and base_name(mat_names[m]) == want_mats[0]:
                        primary = m
                        break
        if primary is None:
            for m in mats:
                if want_mats and base_name(mat_names[m]) == want_mats[0]:
                    primary = m
                    break
        if primary is None:
            primary = mats[0]
        pm = pf.materials[primary]
        d = [float(x) for x in pm.diffuse]
        out["primary"] = mat_names[primary]
        out["diffuse"] = [round(x, 4) for x in d]
        out["ambient"] = [round(float(x), 4) for x in pm.ambient]
        tp = tex_of(primary)
        out["texture"] = os.path.basename(tp) if tp else None
        ok = False
        if typ in ("image", "alpha_image"):
            ref = ref_image_path(ap["image"])
            if tp is None or not os.path.isfile(tp):
                out["why"] = "テクスチャなし (灰色/単色になる)" if tp is None else "テクスチャのファイルが無い"
                ok = False
            else:
                A = read_image(tp)
                R = read_image(ref) if ref else None
                if R is None:
                    out["why"] = "答えの画像が無い"
                elif A.shape == R.shape:
                    md = float(np.abs(A - R).mean())
                    out["pixel_mean_abs_diff"] = round(md, 5)
                    out["pixel_hash_equal"] = img_hash(A) == img_hash(R)
                    ok = md < 1.0 / 255
                else:
                    ptris = np.concatenate([comps[c]["tris"] for c in cis if comps[c]["mat"] == primary])
                    vis = uv_sampled_mean(A, P, UV, F, ptris)
                    ma, mr = vis[0], R[..., :3].mean((0, 1))
                    out["baked_image_mean"] = A[..., :3].mean((0, 1)).round(3).tolist()
                    out["visible_mean"] = ma.round(3).tolist()
                    out["ref_mean"] = mr.round(3).tolist()
                    out["mean_diff"] = round(float(np.abs(ma - mr).max()), 4)
                    ok = out["mean_diff"] < 0.06
                    out["note"] = "サイズが違う (ベイク) ので、面に貼られて見える色 (UV で引いた平均) を元画像の平均と比較"
                if typ == "alpha_image" and A is not None:
                    frac = float((A[..., 3] < 0.5).mean())
                    out["transparent_pixel_fraction"] = round(frac, 3)
                    ref_frac = float((R[..., 3] < 0.5).mean()) if R is not None else None
                    out["ref_transparent_fraction"] = None if ref_frac is None else round(ref_frac, 3)
                    ok = ok and frac > 0.05
        elif typ == "procedural":
            if tp is None or not os.path.isfile(tp):
                out["why"] = "ベイク画像なし"
                ok = False
                dr = ap["dominant_rgb"]
                out["flat_vs_dominant"] = round(max(abs(d[i] - dr[i]) for i in range(3)), 3)
            else:
                A = read_image(tp)
                ptris = np.concatenate([comps[c]["tris"] for c in cis if comps[c]["mat"] == primary])
                ma = uv_sampled_mean(A, P, UV, F, ptris)[0]
                dr = np.array(ap["dominant_rgb"])
                out["baked_image_mean"] = A[..., :3].mean((0, 1)).round(3).tolist()
                out["visible_mean"] = ma.round(3).tolist()
                out["dominant_rgb"] = dr.tolist()
                out["mean_diff"] = round(float(np.abs(ma - dr).max()), 4)
                ok = out["mean_diff"] < 0.1
        elif typ in ("color", "emission", "transparent"):
            rgb = ap["rgb"]
            ds = max(abs(d[i] - rgb[i]) for i in range(3))
            dl = max(abs(d[i] - srgb_to_lin(rgb[i])) for i in range(3))
            out["diff_as_srgb"] = round(ds, 4)
            out["diff_as_linear"] = round(dl, 4)
            out["color_space"] = "sRGB" if ds < 0.03 else ("linear(素通し)" if dl < 0.03 else "?")
            if tp is not None:
                out["note"] = "テクスチャ付き"
            ok = ds < 0.03
            if typ == "transparent":
                out["alpha"] = round(d[3], 3)
                out["alpha_want"] = ap["alpha"]
                ok = ok and abs(d[3] - ap["alpha"]) < 0.05
                out["alpha_ok"] = abs(d[3] - ap["alpha"]) < 0.05
            else:
                ok = ok and d[3] > 0.99
        else:
            ok = True
        return bool(ok), out

    present, wrong_pos, wrong_look, look_linear_only = [], [], [], []
    for o in objs:
        cis = assigned[o["name"]]
        if not o["should_export"]:
            res["excluded"][o["name"]] = {"components": len(cis), "tris": int(sum(len(comps[c]["tris"]) for c in cis)),
                                          "materials": sorted({mat_names[comps[c]["mat"]] for c in cis})}
            continue
        r = {"components": len(cis)}
        if not cis:
            r["present"] = False
            res["objects"][o["name"]] = r
            continue
        lo = np.min([comps[c]["lo"] for c in cis], 0)
        hi = np.max([comps[c]["hi"] for c in cis], 0)
        ctr = (lo + hi) / 2
        exp = centers[o["name"]]
        dist_m = float(np.linalg.norm(ctr - exp)) / SCALE
        inside = bool(np.all(exp >= lo - 0.02 * SCALE) and np.all(exp <= hi + 0.02 * SCALE))
        uniq = int(len(np.unique(qid[np.unique(np.concatenate([comps[c]["verts"] for c in cis]))])))
        want_v = o.get("approx_vertex_count") or 0
        tris = np.concatenate([comps[c]["tris"] for c in cis])
        r.update({
            "present": True,
            "center_dist_m": round(dist_m, 4),
            "center_inside_bbox": inside,
            "size_m": ((hi - lo) / SCALE)[[0, 2, 1]].round(3).tolist(),
            "unique_positions": uniq,
            "approx_vertex_count": want_v,
            "vertex_ratio": round(uniq / want_v, 3) if want_v else None,
            "tris": int(len(tris)),
            "winding_agree": round(float(agree[tris].mean()), 4),
            "negative_world_scale": o.get("negative_world_scale"),
        })
        pos_ok = dist_m < 0.03
        r["position_ok"] = pos_ok
        ok_look, look = judge_appearance(o, cis)
        r["appearance_ok"] = ok_look
        r["appearance"] = look
        res["objects"][o["name"]] = r
        present.append(o["name"])
        if not pos_ok:
            wrong_pos.append(o["name"])
        if not ok_look:
            wrong_look.append(o["name"])
            if look.get("color_space") == "linear(素通し)":
                look_linear_only.append(o["name"])

    exp_names = [o["name"] for o in objs if o["should_export"]]
    missing = [n for n in exp_names if not res["objects"].get(n, {}).get("present")]
    wrongly = [n for n, v in res["excluded"].items() if v["components"] > 0]
    excluded_mats = set()
    for o in objs:
        if not o["should_export"]:
            for mt in o.get("materials") or []:
                if not any(byname[x]["should_export"] for x in owners_by_mat.get(mt, ())) and mt not in src_mats:
                    excluded_mats.add(mt)
    wrong_mats_present = sorted({mat_names[i] for i in range(len(mat_names)) if base_name(mat_names[i]) in excluded_mats})
    count_off = [n for n in present if res["objects"][n]["vertex_ratio"] is not None
                 and not (0.6 <= res["objects"][n]["vertex_ratio"] <= 1.7)]
    winding_bad = [n for n in present if res["objects"][n]["winding_agree"] < 0.9]

    # 材質ごとの一覧 (灰色判定用)
    for i, m in enumerate(pf.materials):
        tp = tex_of(i)
        res["materials"].append({"i": i, "name": m.name, "diffuse": [round(float(x), 4) for x in m.diffuse],
                                 "ambient": [round(float(x), 4) for x in m.ambient],
                                 "texture": os.path.basename(tp) if tp else None,
                                 "texture_exists": bool(tp and os.path.isfile(tp)),
                                 "faces": m.face_count, "double_sided": bool(m.double_sided)})

    # ---- 鏡写しの確認 ----
    mirror = {}

    def comp_centers(owner, pred):
        return [comps[c]["center"] / SCALE for c in assigned.get(owner, []) if pred(mat_names[comps[c]["mat"]])]

    if "Shelf_Link_A" in assigned and "Shelf_Link_B" in assigned:
        ca, cb = centers["Shelf_Link_A"] / SCALE, centers["Shelf_Link_B"] / SCALE
        rows = []
        for mn in sorted({base_name(mat_names[comps[c]["mat"]]) for c in assigned["Shelf_Link_A"]}):
            if not mn.startswith("LibBook"):
                continue
            xa = sorted(round(float(p[0] - ca[0]), 3) for p in comp_centers("Shelf_Link_A", lambda n, mn=mn: base_name(n) == mn))
            xb = sorted(round(float(-(p[0] - cb[0])), 3) for p in comp_centers("Shelf_Link_B", lambda n, mn=mn: base_name(n) == mn))
            rows.append({"book": mn, "A_dx": xa, "B_dx_negated": xb, "mirrored": bool(len(xa) == len(xb) and np.allclose(xa, xb, atol=0.01))})
        mirror["shelf_books"] = rows
    for a_, b_ in (("Cabinet_A", "Cabinet_B"), ("Teacher_Pedestal_L", "Teacher_Pedestal_R")):
        if a_ in assigned and b_ in assigned:
            ca, cb = centers[a_] / SCALE, centers[b_] / SCALE
            ha = [round(float(p[0] - ca[0]), 3) for p in comp_centers(a_, lambda n: n.startswith("Metal_"))]
            hb = [round(float(p[0] - cb[0]), 3) for p in comp_centers(b_, lambda n: n.startswith("Metal_"))]
            mirror[a_ + "/" + b_] = {"handle_dx_A": ha, "handle_dx_B": hb,
                                     "mirrored": bool(ha and hb and np.allclose(sorted(ha), sorted(-x for x in hb), atol=0.02))}
    res["checks"]["mirror"] = mirror

    rep = None
    if a.report and os.path.isfile(a.report):
        rep = json.load(open(a.report, encoding="utf-8"))
    res["summary"] = {
        "expected_objects": len(exp_names),
        "present": len(present),
        "missing": missing,
        "wrongly_included": wrongly,
        "excluded_only_materials_present": wrong_mats_present,
        "wrong_position": wrong_pos,
        "wrong_appearance": wrong_look,
        "wrong_appearance_linear_color_only": look_linear_only,
        "vertex_count_off": count_off,
        "winding_bad": winding_bad,
        "exported_ok": len([n for n in present if n not in wrong_pos and n not in wrong_look]),
        "pmx_valid": len(problems) == 0,
        "validate_problem_count": len(problems),
        "readers_agree": (None if mmd_pmx is None else bool(same and face_same and mat_same and tex_same and (pos_diff is not None and pos_diff < 1e-5))),
        "vertices": len(P), "faces": len(F), "materials": len(pf.materials), "textures": len(pf.textures),
        "bones": len(pf.bones), "morphs": len(pf.morphs),
        "textures_missing_files": len(missing_tex),
        "materials_without_texture": sum(1 for m in res["materials"] if m["texture"] is None),
        "report_manual": (rep or {}).get("manual"),
        "report_warnings": (rep or {}).get("warnings"),
        "eval_seconds": round(time.time() - t0, 2),
    }
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    s = res["summary"]
    print("[eval_room] %s 出る対象=%d 入った=%d 欠け=%d 余計=%d 位置ずれ=%d 見た目違い=%d (線形色のみ %d) validate=%d readers_agree=%s"
          % (a.label, s["expected_objects"], s["present"], len(missing), len(wrongly), len(wrong_pos), len(wrong_look),
             len(look_linear_only), len(problems), s["readers_agree"]))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
