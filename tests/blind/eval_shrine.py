# -*- coding: utf-8 -*-
"""
eval_shrine.py  -- 初見ステージ「神社の境内・夜祭り」の変換結果を、report.json の自己申告に頼らず判定する。

使い方 (Blender 内で動く。元 .blend を開いた状態で実行する。Blender 4.2 / 5.2 両対応):
  <Blender> -b <shrine.blend> --factory-startup --python-exit-code 1 -P eval_shrine.py -- \
      --manifest <manifest.json> --pmx <変換した.pmx> --out <判定結果.json> \
      [--report <report.json>] [--mode s2p|baseline] [--mmd-tools <blender_mmd_tools の親フォルダ>] [--scale 12.5]

やること:
  1. PMX を stage2pmx/pmx_reader.py の load + validate と、MMD Tools の core/pmx reader の 2 つで独立に読み、中身が一致するか確かめる
  2. 元 .blend を Blender 自身に評価させ(モディファイア・パーティクル・GN・コレクションインスタンス展開後)、
     オブジェクトごとの頂点が PMX 座標 (x, z, y)*scale の位置に実在するか(被覆率)、インスタンスが何個見つかるか、
     manifest の world_bbox_center と合うかを調べる。should_export=false のものが紛れ込んでいないかも調べる
  3. manifest の appearance(image/procedural/color/transparent/alpha_image/emission)ごとに、PMX の材質・テクスチャの実ファイルを
     画素レベルで調べる(元画像との一致・ベイク画像を面の UV で拾った平均色・diffuse・アルファ)
  4. ボーン・材質モーフ(非表示)・表示枠が揃っているか(s2p モードのみ)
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

sys.dont_write_bytecode = True

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import kdtree  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.normpath(os.path.join(HERE, "..", "..", "stage2pmx"))
DEFAULT_MMDT = os.path.join(os.environ.get("S2P_SCRATCH") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "s2p_scratch"), "blender_mmd_tools")
EPS = 0.05          # PMX 単位(=4mm)。頂点位置が一致したとみなす距離
COVER_OK = 0.90     # 被覆率がこれ以上なら「入っている」
SAMPLE_MAX = 4000   # オブジェクトごとに調べる頂点数の上限


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--pmx", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--report", default=None)
    p.add_argument("--mode", choices=["s2p", "baseline"], default="s2p")
    p.add_argument("--mmd-tools", default=os.environ.get("S2P_MMD_TOOLS_PATH", DEFAULT_MMDT))
    p.add_argument("--scale", type=float, default=12.5)
    return p.parse_args(argv)


def load_module(name, path, extra_path=None):
    if extra_path and extra_path not in sys.path:
        sys.path.insert(0, extra_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def s2l(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def l2s(c):
    c = max(0.0, c)
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def cdist(a, b):
    return float(max(abs(float(x) - float(y)) for x, y in zip(a[:3], b[:3])))


def rnd(v, n=3):
    return [round(float(x), n) for x in v]


def base_name(n):
    return re.sub(r"\.\d{3}$", "", n or "")


# ---------------------------------------------------------------------------
# 1. PMX を 2 つの reader で読む
# ---------------------------------------------------------------------------

def read_pmx(a, out):
    pr = load_module("s2p_eval_pmx_reader", os.path.join(PKG, "pmx_reader.py"), PKG)
    pf = pr.load(a.pmx)
    probs_strict = pr.validate(a.pmx, stage2pmx=True, check_textures=True)
    probs_plain = pr.validate(a.pmx, stage2pmx=False, check_textures=True)
    out["pmx_reader"] = {
        "summary": {k: v for k, v in pr.summarize(pf).items() if k in ("version", "vertices", "faces", "textures", "materials", "bones", "morphs", "display_frames")},
        "validate_stage2pmx_problems": probs_strict,
        "validate_plain_problems": probs_plain,
    }
    # MMD Tools の reader(答え合わせ用。アドオン登録はせず、core/pmx だけを単体で読み込む)
    mt_path = os.path.join(a.mmd_tools, "mmd_tools", "core", "pmx", "__init__.py")
    mtx = {"loaded": False}
    try:
        if os.environ.get("S2P_NO_ORACLE") == "1":
            raise RuntimeError("S2P_NO_ORACLE=1(MMD Tools との突き合わせは未実施)")
        mtp = load_module("s2p_eval_mmdt_pmx", mt_path)
        import logging
        logging.disable(logging.CRITICAL)
        m = mtp.load(a.pmx)
        logging.disable(logging.NOTSET)
        mtx["loaded"] = True
        mtx["counts"] = {"vertices": len(m.vertices), "faces": len(m.faces), "textures": len(m.textures),
                         "materials": len(m.materials), "bones": len(m.bones), "morphs": len(m.morphs), "display": len(m.display)}
        diffs = []
        if len(m.vertices) != len(pf.positions):
            diffs.append("頂点数が違う %d/%d" % (len(m.vertices), len(pf.positions)))
        else:
            co = np.array([v.co for v in m.vertices], dtype=np.float64)
            d = float(np.abs(co - pf.positions).max()) if len(co) else 0.0
            mtx["max_position_diff"] = d
            if d > 1e-4:
                diffs.append("頂点位置の差 %.6f" % d)
            uv = np.array([v.uv for v in m.vertices], dtype=np.float64)
            du = float(np.abs(uv - pf.uvs).max()) if len(uv) else 0.0
            mtx["max_uv_diff"] = du
            if du > 1e-4:
                diffs.append("UV の差 %.6f" % du)
            wb = np.array([v.weight.bones[0] if v.weight.bones else -1 for v in m.vertices])
            if not np.array_equal(wb, pf.weight_bones[:, 0]):
                diffs.append("頂点のボーン番号が違う")
        mf = np.array(m.faces, dtype=np.int64)[:, ::-1] if m.faces else np.zeros((0, 3), np.int64)
        if mf.shape != pf.faces.shape or not np.array_equal(mf, pf.faces.astype(np.int64)):
            diffs.append("面の並びが違う")
        if len(m.materials) != len(pf.materials):
            diffs.append("材質数が違う")
        else:
            for i, (mm, pm) in enumerate(zip(m.materials, pf.materials)):
                if mm.vertex_count // 3 != pm.face_count:
                    diffs.append("材質[%d] 面数 %d/%d" % (i, mm.vertex_count // 3, pm.face_count))
                if mm.name != pm.name:
                    diffs.append("材質[%d] 名前 %r/%r" % (i, mm.name, pm.name))
                if cdist(mm.diffuse, pm.diffuse) > 1e-5 or abs(mm.diffuse[3] - pm.diffuse[3]) > 1e-5:
                    diffs.append("材質[%d] diffuse" % i)
                if mm.texture != pm.texture:
                    diffs.append("材質[%d] texture 番号 %d/%d" % (i, mm.texture, pm.texture))
        tp = [os.path.normpath(t.path) for t in m.textures]
        tq = [pr.texture_file(a.pmx, t) for t in pf.textures]
        if tp != tq:
            diffs.append("テクスチャのパスが違う")
        mtx["texture_files_missing"] = [p for p in tp if not os.path.isfile(p)]
        if len(m.bones) != len(pf.bones) or any(b1.name != b2.name for b1, b2 in zip(m.bones, pf.bones)):
            diffs.append("ボーンが違う")
        if len(m.morphs) != len(pf.morphs) or any(x.name != y.name for x, y in zip(m.morphs, pf.morphs)):
            diffs.append("モーフが違う")
        mtx["diffs_vs_pmx_reader"] = diffs
    except Exception as exc:  # 読めないこと自体を記録する
        mtx["error"] = "%s: %s" % (type(exc).__name__, exc)
    out["mmd_tools_reader"] = mtx
    return pr, pf


# ---------------------------------------------------------------------------
# 2. 元 .blend を Blender に評価させて、オブジェクトごとの「あるはずの頂点」を作る
# ---------------------------------------------------------------------------

def mesh_co(me):
    n = len(me.vertices)
    a = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def world(co, mw):
    m = np.array(mw, dtype=np.float64)
    return co @ m[:3, :3].T + m[:3, 3]


def eval_geometry(names_of_interest):
    dg = bpy.context.evaluated_depsgraph_get()
    own = {}            # key -> [arrays]  (instance でない自分の形)
    inst = {}           # key -> [arrays]  (インスタンス 1 個ずつ)
    hidden_emitters = []
    cache = {}
    for di in dg.object_instances:
        ob = di.object
        if di.is_instance:
            par = di.parent
            if par is None:
                continue
            key = par.original.name
            if ob.original.name == key:      # カーブ/文字が自分自身のインスタンスとして出る分は二重計上しない
                continue
            ck = (ob.name, ob.type, ob.data.as_pointer() if ob.data else 0)
            co = cache.get(ck)
            if co is None:
                co = _local_co(ob)
                cache[ck] = co
            if co is None or not len(co):
                continue
            inst.setdefault(key, []).append(world(co, di.matrix_world))
        else:
            key = ob.original.name
            if ob.type not in ("MESH", "CURVE", "FONT", "SURFACE", "META"):
                continue
            co = _local_co(ob)
            if co is None or not len(co):
                continue
            orig = ob.original
            if orig.particle_systems and not orig.show_instancer_for_render:
                hidden_emitters.append(key)
                inst.setdefault("__hidden_emitter__" + key, []).append(world(co, di.matrix_world))
                continue
            own.setdefault(key, []).append(world(co, di.matrix_world))
    return own, inst, hidden_emitters


def _local_co(ob):
    try:
        if ob.type == "MESH":
            return mesh_co(ob.data)
        me = ob.to_mesh()
        co = mesh_co(me) if me is not None else None
        ob.to_mesh_clear()
        return co
    except Exception:
        return None


def raw_geometry(obj):
    """評価に出てこない(隠した/除外した)オブジェクトの、元の形のワールド座標。"""
    if obj.type == "MESH":
        return world(mesh_co(obj.data), obj.matrix_world)
    if obj.type in ("CURVE", "FONT"):
        try:
            me = obj.to_mesh()
            co = world(mesh_co(me), obj.matrix_world)
            obj.to_mesh_clear()
            return co
        except Exception:
            return None
    return None


def to_pmx(co, scale):
    return co[:, [0, 2, 1]] * scale


def sample(co, n=SAMPLE_MAX):
    if len(co) <= n:
        return co
    idx = np.linspace(0, len(co) - 1, n).astype(int)
    return co[idx]


# ---------------------------------------------------------------------------
# 3. 画像
# ---------------------------------------------------------------------------

_IMG = {}


def load_pixels(path):
    path = os.path.normpath(path)
    if path in _IMG:
        return _IMG[path]
    if not os.path.isfile(path):
        _IMG[path] = None
        return None
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    bpy.data.images.remove(img)
    q = np.round(px * 255).astype(np.uint8)
    rec = {"w": w, "h": h, "px": px, "sha": hashlib.sha256(q.tobytes()).hexdigest()[:16],
           "mean": rnd(px.reshape(-1, 4).mean(axis=0), 4), "alpha_lt_half": float((px[..., 3] < 0.5).mean())}
    _IMG[path] = rec
    return rec


def sample_tex(rec, uvs):
    """PMX の UV(u, v_pmx) で画像を拾う(繰り返しあり)。Blender の pixels は下の行が先。"""
    u = np.mod(uvs[:, 0], 1.0)
    v = np.mod(1.0 - uvs[:, 1], 1.0)
    x = np.clip((u * rec["w"]).astype(int), 0, rec["w"] - 1)
    y = np.clip((v * rec["h"]).astype(int), 0, rec["h"] - 1)
    return rec["px"][y, x]


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    a = args()
    out = {"pmx": a.pmx, "manifest": a.manifest, "mode": a.mode, "blender": bpy.app.version_string,
           "blend": bpy.data.filepath}
    man = json.load(open(a.manifest, encoding="utf-8"))
    src_tex = os.path.join(os.path.dirname(a.manifest), "textures")
    pr, pf = read_pmx(a, out)

    P = pf.positions.astype(np.float64)
    F = pf.faces.astype(np.int64)
    UV = pf.uvs.astype(np.float64)
    nmat = len(pf.materials)
    face_mat = np.zeros(len(F), dtype=np.int64)
    start = 0
    ranges = []
    for i, m in enumerate(pf.materials):
        face_mat[start:start + m.face_count] = i
        ranges.append((start, start + m.face_count))
        start += m.face_count
    vert_mat = np.full(len(P), -1, dtype=np.int64)
    for i, (s, e) in enumerate(ranges):
        vert_mat[F[s:e].ravel()] = i
    kd = kdtree.KDTree(len(P))
    for i, c in enumerate(P):
        kd.insert(c, i)
    kd.balance()

    def tex_path(mi):
        t = pf.materials[mi].texture
        if t is None or t < 0 or t >= len(pf.textures):
            return None
        return pr.texture_file(a.pmx, pf.textures[t])

    # --- あるはずの形
    own, inst, hidden_emitters = eval_geometry(None)
    out["hidden_render_emitters"] = hidden_emitters
    objs = man["objects"]
    expected_true = []
    rows = []
    for o in objs:
        name = o["name"]
        geo_own = own.get(name, [])
        geo_inst = inst.get(name, [])
        allco = [g for g in geo_own + geo_inst]
        if not allco:
            ob = bpy.data.objects.get(name)
            rc = raw_geometry(ob) if ob is not None else None
            if rc is not None and len(rc):
                allco = [rc]
                src = "raw"
            else:
                src = "none"
        else:
            src = "evaluated"
        co = np.concatenate(allco) if allco else np.zeros((0, 3))
        rows.append({"o": o, "co": co, "own": geo_own, "inst": geo_inst, "src": src})
        if o["should_export"] and len(co):
            expected_true.append(co)
    # 判定の土台: should_export=true の全頂点(PMX 座標)
    allt = to_pmx(np.concatenate(expected_true), a.scale) if expected_true else np.zeros((0, 3))
    kdt = kdtree.KDTree(len(allt))
    for i, c in enumerate(allt):
        kdt.insert(c, i)
    kdt.balance()

    def covered(pts):
        hit = 0
        mats = {}
        for c in pts:
            found = kd.find_range(c, EPS)
            if found:
                hit += 1
                for _, j, _ in found:
                    mi = int(vert_mat[j])
                    mats[mi] = mats.get(mi, 0) + 1
        return hit, mats

    objects_out = []
    for r in rows:
        o, co = r["o"], r["co"]
        rec = {"name": o["name"], "type": o["type"], "should_export": o["should_export"],
               "appearance": o["appearance"].get("type"), "geometry_source": r["src"], "expected_vertices": int(len(co))}
        cm = o.get("world_bbox_center")
        if len(co):
            pc = to_pmx(co, a.scale)
            mn, mx = co.min(axis=0), co.max(axis=0)
            my_center = (mn + mx) / 2
            rec["my_bbox_center"] = rnd(my_center)
            if cm:
                rec["manifest_center_err_m"] = round(float(np.abs(np.array(cm) - my_center).max()), 3)
            sp = sample(pc)
            hit, mats = covered(sp)
            rec["coverage"] = round(hit / len(sp), 4)
            rec["pmx_materials"] = {pf.materials[k].name if k >= 0 else "(none)": v for k, v in sorted(mats.items(), key=lambda t: -t[1])}
            rec["_mats"] = mats
            if not o["should_export"]:
                # 本来出る形と重なっていない(=このオブジェクトでしか説明できない)頂点が PMX にあるか
                unexplained = 0
                for c in sp:
                    if kd.find_range(c, EPS) and not kdt.find_range(c, EPS):
                        unexplained += 1
                rec["unexplained_hits"] = unexplained
                rec["unexplained_frac"] = round(unexplained / len(sp), 4)
        if cm:
            cpm = np.array([cm[0], cm[2], cm[1]]) * a.scale
            _, j, d = kd.find(cpm)
            rec["center_nearest_pmx_vertex_m"] = round(d / a.scale, 3) if d is not None else None
            rec["pmx_vertices_within_2m_of_center"] = len(kd.find_range(cpm, 2.0 * a.scale))
        if r["inst"]:
            found = 0
            for g in r["inst"]:
                s2 = sample(to_pmx(g, a.scale), 24)
                h, _ = covered(s2)
                if h >= 0.8 * len(s2):
                    found += 1
            rec["instance_objects_expected"] = len(r["inst"])
            rec["instance_objects_found"] = found
            rec["manifest_instances"] = o.get("instances")
        objects_out.append(rec)

    # --- 入っている/いない
    missing, partial, wrongly = [], [], []
    for rec in objects_out:
        if rec["should_export"]:
            if rec["expected_vertices"] == 0:
                missing.append(rec["name"] + "(形が評価できない)")
            elif rec["coverage"] < 0.5:
                missing.append(rec["name"])
            elif rec["coverage"] < COVER_OK or (rec.get("instance_objects_expected") and rec["instance_objects_found"] < 0.9 * rec["instance_objects_expected"]):
                partial.append(rec["name"])
        else:
            if rec.get("unexplained_frac", 0) >= 0.5 and rec.get("unexplained_hits", 0) >= 3:
                wrongly.append(rec["name"])
    # PMX にあるのに、出るべき形のどれでも説明できない頂点(=余計なもの)
    extra_idx = [i for i, c in enumerate(P) if not kdt.find_range(c, EPS)]
    extra = {}
    for i in extra_idx:
        mi = int(vert_mat[i])
        e = extra.setdefault(mi, {"material": pf.materials[mi].name if mi >= 0 else "(面なし)", "vertices": 0, "min": None, "max": None})
        e["vertices"] += 1
        c = P[i] / a.scale
        c = np.array([c[0], c[2], c[1]])
        e["min"] = c if e["min"] is None else np.minimum(e["min"], c)
        e["max"] = c if e["max"] is None else np.maximum(e["max"], c)
    for e in extra.values():
        e["bbox_min_blender"] = rnd(e.pop("min"), 2)
        e["bbox_max_blender"] = rnd(e.pop("max"), 2)
    # 余計な頂点が、出ないはずのオブジェクト(隠したエミッタなど)と一致するか
    for hk, garr in inst.items():
        if hk.startswith("__hidden_emitter__"):
            g = to_pmx(np.concatenate(garr), a.scale)
            h, mats = covered(g)
            out.setdefault("hidden_emitter_check", {})[hk[len("__hidden_emitter__"):]] = {
                "emitter_vertices": int(len(g)), "found_in_pmx": h,
                "materials": {pf.materials[k].name if k >= 0 else "(none)": v for k, v in mats.items()}}
            if h >= 0.9 * len(g):
                wrongly.append(hk[len("__hidden_emitter__"):] + "(エミッタの面。レンダーでは描かない設定)")
    out["extra_geometry"] = {"vertices": len(extra_idx), "by_material": list(extra.values())}

    # --- 見た目
    appearance = []
    used_mats = set()
    for rec, r in zip(objects_out, rows):
        o = r["o"]
        if not o["should_export"] or "_mats" not in rec:
            continue
        mats = rec["_mats"]
        for part in o.get("parts") or []:
            mname = part["material"]
            ap = part["appearance"]
            cands = [k for k in mats if k >= 0 and base_name(pf.materials[k].name) == mname]
            item = {"object": o["name"], "material": mname, "type": ap["type"], "pmx_material": None, "ok": False}
            if not cands:
                # 名前で見つからない: その物体で一番多く使われている材質を参考に出す
                item["note"] = "PMX にこの材質名の面が見つからない(物体の頂点に付いている材質: %s)" % (
                    ", ".join(pf.materials[k].name if k >= 0 else "(none)" for k in list(mats)[:4]))
                appearance.append(item)
                continue
            mi = max(cands, key=lambda k: mats[k])
            used_mats.add(mi)
            pm = pf.materials[mi]
            item["pmx_material"] = pm.name
            item["diffuse"] = rnd(pm.diffuse, 3)
            item["ambient"] = rnd(pm.ambient, 3)
            tp = tex_path(mi)
            item["texture"] = os.path.relpath(tp, os.path.dirname(a.pmx)) if tp else None
            s, e = ranges[mi]
            fuv = UV[F[s:e]].mean(axis=1) if e > s else np.zeros((0, 2))
            trec = load_pixels(tp) if tp else None
            if tp and trec is None:
                item["note"] = "テクスチャのファイルが無い"
            tex_mean = None
            if trec is not None and len(fuv):
                smp = sample_tex(trec, fuv)
                tex_mean = smp.mean(axis=0)
                item["texture_mean_on_faces_srgb"] = rnd(tex_mean, 3)
                item["texture_alpha_lt_half_in_image"] = round(trec["alpha_lt_half"], 3)
            eff = np.array(pm.diffuse[:3]) * (tex_mean[:3] if tex_mean is not None else 1.0)
            item["effective_rgb"] = rnd(eff, 3)
            t = ap["type"]
            if t in ("image", "alpha_image"):
                src = load_pixels(os.path.join(src_tex, ap["image"]))
                if trec is None:
                    item["note"] = "画像が付いていない(灰色/単色になる)"
                elif src is None:
                    item["note"] = "元画像が見つからない"
                else:
                    same_size = (trec["w"], trec["h"]) == (src["w"], src["h"])
                    mad = float(np.abs(trec["px"] - src["px"]).mean()) if same_size else None
                    item["same_as_source"] = {"size": same_size, "mean_abs_diff": None if mad is None else round(mad, 5),
                                              "sha_equal": trec["sha"] == src["sha"]}
                    ok = same_size and mad is not None and mad < 2 / 255
                    if ok and cdist(pm.diffuse, (1, 1, 1)) > 0.02:
                        item["note"] = "画像は同じだが diffuse が白でない(色が掛かる)"
                    if t == "alpha_image":
                        item["alpha_ok"] = trec["alpha_lt_half"] > 0.05
                        ok = ok and item["alpha_ok"]
                    # Mapping のタイルが UV に入っているか(gravel 33x43 / paving 4x28)
                    if len(fuv):
                        span = UV[F[s:e]].reshape(-1, 2)
                        item["uv_span"] = rnd(span.max(axis=0) - span.min(axis=0), 2)
                    item["ok"] = bool(ok)
            elif t == "procedural":
                want = ap["dominant_rgb"]
                item["want_srgb"] = want
                if trec is None:
                    item["note"] = "ベイク画像が無い(単色になる)"
                item["err"] = round(cdist(eff, want), 3)
                item["ok"] = bool(trec is not None and item["err"] <= 0.15)
            elif t in ("color", "emission", "transparent"):
                want = ap["rgb"]
                item["want_srgb"] = want
                item["want_linear"] = rnd([s2l(c) for c in want], 3)
                e_s = cdist(eff, want)
                e_l = cdist(eff, item["want_linear"])
                item["err_vs_srgb"] = round(e_s, 3)
                item["err_vs_linear"] = round(e_l, 3)
                item["written_as"] = "sRGB(見た目どおり)" if e_s <= 0.06 else ("リニア値(MMD では暗く/濃く見える)" if e_l <= 0.06 else "どちらとも違う")
                ok = e_s <= 0.06 or e_l <= 0.06
                if t == "transparent":
                    item["alpha"] = round(float(pm.diffuse[3]), 3)
                    item["want_alpha"] = ap["alpha"]
                    ok = ok and abs(pm.diffuse[3] - ap["alpha"]) <= 0.1
                if t == "emission":
                    item["format_limit"] = "PMX に発光は無い(色だけ)"
                item["ok"] = bool(ok)
            appearance.append(item)
    out["appearance"] = appearance

    # --- ボーン・モーフ・表示枠
    struct = {}
    wb = pf.weight_bones[:, 0]
    struct["bones"] = len(pf.bones)
    struct["morphs"] = len(pf.morphs)
    struct["display_frames"] = [(fr.name, len(fr.items)) for fr in pf.display_frames]
    if a.mode == "s2p":
        mat_bones = {}
        for i, (s, e) in enumerate(ranges):
            vs = np.unique(F[s:e].ravel())
            mat_bones[i] = set(int(b) for b in np.unique(wb[vs]))
        multi = [pf.materials[i].name for i, bs in mat_bones.items() if len(bs) != 1]
        morph_problems = []
        bone_covered = {}
        for mo in pf.morphs:
            if mo.kind != 8:
                morph_problems.append("%s: 材質モーフではない" % mo.name)
                continue
            ms = [off.material for off in mo.offsets]
            hides = all(off.operation == 0 and abs(off.diffuse[3]) < 1e-6 for off in mo.offsets)
            if not hides:
                morph_problems.append("%s: diffuse の不透明度を 0 にする乗算になっていない" % mo.name)
            bs = set()
            for k in ms:
                bs |= mat_bones.get(k, set())
            if len(bs) != 1:
                morph_problems.append("%s: 対象材質が %d 本のボーンにまたがる" % (mo.name, len(bs)))
            else:
                b = bs.pop()
                bone_covered.setdefault(b, set()).update(ms)
        # 各パーツボーンについて、そのボーンの材質を全部消せるモーフがあるか
        bones_without_morph = []
        for b in range(1, len(pf.bones)):
            mine = {i for i, bs in mat_bones.items() if b in bs}
            if mine and bone_covered.get(b, set()) != mine:
                bones_without_morph.append(pf.bones[b].name)
        unused_bones = [pf.bones[b].name for b in range(1, len(pf.bones)) if not any(b in bs for bs in mat_bones.values())]
        struct.update({"materials_spanning_bones": multi, "morph_problems": morph_problems,
                       "part_bones_without_full_hide_morph": bones_without_morph, "bones_with_no_vertices": unused_bones,
                       "root_bone": pf.bones[0].name if pf.bones else None})
        # パーツ(一番上の親)ごとに 1 本のボーンか
        top_bone = {}
        for rec in objects_out:
            if rec["should_export"] and rec.get("_mats"):
                bs = set()
                for k in rec["_mats"]:
                    if k >= 0:
                        bs |= mat_bones[k]
                top_bone[rec["name"]] = sorted(pf.bones[b].name for b in bs)
        struct["object_to_bones"] = top_bone
    out["structure"] = struct

    # 材質ごとのまとめ(灰色・誤り)
    bad = [x for x in appearance if not x["ok"]]
    gray = [x for x in appearance if x.get("pmx_material") and not x.get("texture") and x["type"] in ("image", "alpha_image", "procedural")]
    srcmats_bad = sorted({x["material"] for x in bad})
    out["verdict"] = {
        "expected_objects": sum(1 for o in objs if o["should_export"]),
        "exported_ok": sum(1 for r in objects_out if r["should_export"] and r["name"] not in missing and r["name"] not in partial),
        "missing": missing, "partial": partial, "wrongly_included": wrongly,
        "appearance_checked": len(appearance), "appearance_bad": len(bad),
        "appearance_bad_items": ["%s/%s(%s): %s" % (x["object"], x["material"], x["type"], x.get("note") or x.get("written_as") or ("err=%s" % x.get("err"))) for x in bad],
        "source_materials_bad": srcmats_bad,
        "gray_or_untextured_parts": len(gray),
        "pmx_validate_problems": len(out["pmx_reader"]["validate_stage2pmx_problems" if a.mode == "s2p" else "validate_plain_problems"]),
        "mmd_tools_reader_diffs": out["mmd_tools_reader"].get("diffs_vs_pmx_reader"),
        "extra_vertices": len(extra_idx),
    }
    for rec in objects_out:
        rec.pop("_mats", None)
    out["objects"] = objects_out
    if a.report and os.path.isfile(a.report):
        rep = json.load(open(a.report, encoding="utf-8"))
        out["report_claims"] = {"manual": rep.get("manual"), "warnings": rep.get("warnings"), "counts": rep.get("counts"),
                                "readback": rep.get("readback")}
    out["eval_seconds"] = round(time.time() - t0, 1)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    v = out["verdict"]
    print("[eval_shrine] %s: expected=%d ok=%d missing=%s partial=%s wrongly=%s appearance_bad=%d/%d validate=%d mmdt_diffs=%s extra_v=%d" % (
        bpy.app.version_string, v["expected_objects"], v["exported_ok"], v["missing"], v["partial"], v["wrongly_included"],
        v["appearance_bad"], v["appearance_checked"], v["pmx_validate_problems"], v["mmd_tools_reader_diffs"], v["extra_vertices"]))


main()
