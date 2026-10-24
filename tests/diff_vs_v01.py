# -*- coding: utf-8 -*-
"""
diff_vs_v01.py  --  同じ test_stage を v0.1(MMD Tools 経由・113項目に合格済み)と v0.2(MMD Tools なし)で変換した結果を、
                    「元の材質ごと」に比べる(退行していないことの確認)

    blender -b --factory-startup -P tests/diff_vs_v01.py -- \
        --v01-dir <v0.1 の出力フォルダ> --v02-dir <v0.2 の出力フォルダ> --grade <結果JSON> \
        [--expected tests/expected_v2.json]

比べるもの(材質名 = Blender の元の材質名ごと。v0.2 は材質をパーツ単位に分けるので report.json の
materials[].source_material で集約する。v0.1 は PMX の材質名がそのまま元の名前):
    1. 頂点位置の集合(PMX座標を 1/1000 に丸めて、集合として一致するか。頂点の分割数が違っても良い)
    2. UV の範囲(U/V の最小・最大)
    3. 三角形の数
    4. 使っている画像(同じファイル名 / どちらもベイク / どちらも無し)と、その画像の中身(大きさ・平均色)
    5. 面の向き(面法線と頂点法線の内積が正の割合。v0.2 は 99% 以上)
    6. 材質の値(両面表示・輪郭線・diffuse・specular・shininess・ambient・影のフラグ・トゥーン・スフィア)
    7. 全体の三角形数
意図した違いは expected_v2.json の "diff_allowed" に {"<材質名>.<項目>": "理由"} で書く(書いたものは INFO 扱い)。

終了コード: 0=違いなし、1=違いあり。
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import s2p_testlib as TL  # noqa: E402

SUFFIX_RE = re.compile(r"\.\d{3}$")


def base_name(n):
    return SUFFIX_RE.sub("", n or "")


# ---------------------------------------------------------------------------
# PMX を「元の材質名 -> 情報」に整理する
# ---------------------------------------------------------------------------

def collect_by_source(raw, pmx_dir, name_to_src):
    """raw: parse_pmx_raw の結果。name_to_src(pmx_material_name) -> 元の材質名。
    戻り値: {元の材質名: {"faces": (n,3), "mats": [材質dict...], "textures": [絶対パス|None...]}}"""
    out = {}
    s = 0
    for m in raw["materials"]:
        n = m["index_count"] // 3
        faces = raw["faces"][s:s + n]
        s += n
        src = name_to_src(m["name"])
        a = out.setdefault(src, {"faces": [], "mats": [], "textures": []})
        a["faces"].append(faces)
        a["mats"].append(m)
        t = m["texture"]
        a["textures"].append(os.path.join(pmx_dir, raw["textures"][t].replace("\\", os.sep)) if 0 <= t < len(raw["textures"]) else None)
    for a in out.values():
        a["faces"] = np.concatenate(a["faces"]) if a["faces"] else np.zeros((0, 3), dtype=np.int64)
    return out


def stats(raw, faces):
    vs = np.unique(faces) if len(faces) else np.array([], dtype=np.int64)
    pos = raw["positions"][vs].astype(np.float64)
    uv = raw["uvs"][vs].astype(np.float64)
    ratio, n = TL.face_orientation_ratio(raw["positions"], raw["normals"], faces)
    return {"pos": pos, "uv": uv, "tris": len(faces), "orient": ratio, "orient_n": n}


def round_keys(pos, dec=1000):
    return np.round(pos * dec).astype(np.int64)


def position_set_diff(pa, pb):
    """2つの位置の集合を 1/1000 単位に丸めて比較。丸めの境界でずれた分(±1)は同じとみなす。
    戻り値: (aだけにある数, bだけにある数, aの総数, bの総数)"""
    ka = {tuple(r) for r in round_keys(pa).tolist()}
    kb = {tuple(r) for r in round_keys(pb).tolist()}

    def near(k, S):
        x, y, z = k
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if (x + dx, y + dy, z + dz) in S:
                        return True
        return False

    only_a = sum(1 for k in ka if k not in kb and not near(k, kb))
    only_b = sum(1 for k in kb if k not in ka and not near(k, ka))
    return only_a, only_b, len(ka), len(kb)


def image_stats(path):
    """(幅, 高さ, 平均RGB) 。読めなければ None"""
    try:
        import bpy
    except ImportError:
        return None
    if not path or not os.path.isfile(path):
        return None
    try:
        img = bpy.data.images.load(path, check_existing=False)
        w, h = img.size[0], img.size[1]
        buf = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(buf)
        buf = buf.reshape(-1, img.channels)
        mean = buf[:, :3].mean(axis=0).tolist() if img.channels >= 3 else [float(buf[:, 0].mean())] * 3
        bpy.data.images.remove(img)
        return (w, h, mean)
    except Exception:  # noqa: BLE001
        return None


def tex_kind_v01(path):
    if path is None:
        return "none"
    if os.path.basename(path).lower().endswith("_baked.png"):
        return "baked"
    return "image:" + os.path.basename(path).lower()


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------

def run(v01_dir, v02_dir, allowed=None, scale_tol=0.0):
    R = TL.Results("diff_vs_v01")
    allowed = allowed or {}

    def add(src, aspect, ok, msg_ok, msg_ng):
        key = f"{src}.{aspect}"
        if ok:
            R.add(f"D.{key}", "PASS", msg_ok)
        elif key in allowed or f"*.{aspect}" in allowed:
            R.add(f"D.{key}", "INFO", f"意図した違い({allowed.get(key) or allowed.get('*.' + aspect)}): {msg_ng}")
        else:
            R.add(f"D.{key}", "FAIL", msg_ng)

    pmx01 = [f for f in os.listdir(v01_dir) if f.lower().endswith(".pmx")]
    if len(pmx01) != 1:
        R.add("D.setup.v01", "FAIL", f"v0.1 の出力フォルダに PMX が {len(pmx01)} 個(1 個のはず): {v01_dir}")
        return R
    rep02_path = os.path.join(v02_dir, "report.json")
    if not os.path.isfile(rep02_path):
        R.add("D.setup.v02", "FAIL", f"v0.2 の report.json がありません: {rep02_path}")
        return R
    with open(rep02_path, encoding="utf-8") as f:
        rep02 = json.load(f)
    p01 = os.path.join(v01_dir, pmx01[0])
    try:
        raw01 = TL.parse_pmx_raw(p01)
    except Exception as exc:  # noqa: BLE001
        R.add("D.setup.v01", "FAIL", f"v0.1 の PMX を読めません: {exc}")
        return R
    raws02 = {}
    for p in rep02.get("pmx_files", []):
        inside = os.path.join(v02_dir, os.path.basename(p))
        full = inside if os.path.isfile(inside) else (p if os.path.isabs(p) else os.path.join(v02_dir, p))
        try:
            raws02[os.path.basename(p)] = (TL.parse_pmx_raw(full), os.path.dirname(os.path.abspath(full)))
        except Exception as exc:  # noqa: BLE001
            R.add("D.setup.v02", "FAIL", f"v0.2 の PMX を読めません({p}): {exc}")
            return R
    if not raws02:
        R.add("D.setup.v02", "FAIL", "v0.2 の PMX が 1 つもありません")
        return R

    # v0.1: PMX 材質名 = 元の材質名(複製の ".001" は落とす)
    s01 = collect_by_source(raw01, os.path.dirname(os.path.abspath(p01)), base_name)

    # v0.2: report の (pmx_file, pmx_index) -> source_material
    by_src02 = {}
    rmat = {}
    for m in rep02.get("materials", []):
        rmat[(os.path.basename(m.get("pmx_file", "")), m.get("pmx_index"))] = m
    per_src = defaultdict(lambda: {"faces": [], "mats": [], "textures": [], "reports": [], "raw": None})
    for fname, (raw, pdir) in raws02.items():
        s = 0
        for i, pm in enumerate(raw["materials"]):
            n = pm["index_count"] // 3
            faces = raw["faces"][s:s + n]
            s += n
            rm = rmat.get((fname, i), {})
            src = base_name(rm.get("source_material")) if rm.get("source_material") is not None else None
            t = pm["texture"]
            a = per_src[(src, fname)]
            a["raw"] = raw
            a["faces"].append(faces)
            a["mats"].append(pm)
            a["reports"].append(rm)
            a["textures"].append(os.path.join(pdir, raw["textures"][t].replace("\\", os.sep)) if 0 <= t < len(raw["textures"]) else None)
    # 複数 PMX にまたがる場合はファイルごとに別扱いのまま、source ごとに合算できるよう並べ替える
    srcs02 = defaultdict(list)
    for (src, fname), a in per_src.items():
        srcs02[src].append(a)

    # v0.1 の「材質なし」は MMD Tools が既定の "Material" という名前で出す。v0.2 は source_material=null
    if "Material" in s01 and None in srcs02 and "Material" not in srcs02:
        s01[None] = s01.pop("Material")

    # 総三角形数
    t01 = raw01["n_faces"]
    t02 = sum(r[0]["n_faces"] for r in raws02.values())
    add("(all)", "total_triangles", t01 == t02, f"全体の三角形数が一致({t01})", f"全体の三角形数 v0.1={t01} / v0.2={t02}")

    # 材質の集合
    only01 = sorted(str(k) for k in s01 if k not in srcs02)
    only02 = sorted(str(k) for k in srcs02 if k not in s01)
    add("(all)", "material_set", not only01 and not only02, f"元の材質の集合が一致({len(s01)}種)",
        f"v0.1 にだけある材質={only01[:6]} / v0.2 にだけある材質={only02[:6]}")

    for src in sorted((k for k in s01 if k in srcs02), key=str):
        a1 = s01[src]
        A2 = srcs02[src]
        st1 = stats(raw01, a1["faces"])
        # v0.2 の同じ材質(複数のパーツ/ファイルに分かれている)を合算
        pos2 = np.concatenate([stats(a["raw"], np.concatenate(a["faces"]))["pos"] for a in A2]) if A2 else np.zeros((0, 3))
        sts = [stats(a["raw"], np.concatenate(a["faces"])) for a in A2]
        uv2 = np.concatenate([s["uv"] for s in sts])
        tris2 = sum(s["tris"] for s in sts)
        orient2 = min((s["orient"] for s in sts if s["orient_n"]), default=1.0)
        label = str(src)

        # 1. 三角形
        add(label, "triangles", st1["tris"] == tris2, f"三角形 {tris2}", f"三角形 v0.1={st1['tris']} / v0.2={tris2}")
        # 2. 位置の集合
        oa, ob, na, nb = position_set_diff(st1["pos"], pos2)
        add(label, "positions", oa == 0 and ob == 0, f"頂点位置の集合が一致(異なる位置 {na} 点)",
            f"頂点位置の集合が違う: v0.1 だけ {oa} 点 / v0.2 だけ {ob} 点(v0.1 {na} 点, v0.2 {nb} 点)")
        # 3. UV の範囲
        k1 = {tex_kind_v01(t) for t in a1["textures"]}
        uses_tex = bool(k1 - {"none"}) or any(t is not None for a in A2 for t in a["textures"])
        if len(st1["uv"]) and len(uv2):
            r1 = [st1["uv"][:, 0].min(), st1["uv"][:, 0].max(), st1["uv"][:, 1].min(), st1["uv"][:, 1].max()]
            r2 = [uv2[:, 0].min(), uv2[:, 0].max(), uv2[:, 1].min(), uv2[:, 1].max()]
            same = all(abs(x - y) <= 0.01 for x, y in zip(r1, r2))
            msg_ng = f"UV の範囲が違う v0.1 U[{r1[0]:.2f},{r1[1]:.2f}] V[{r1[2]:.2f},{r1[3]:.2f}] / v0.2 U[{r2[0]:.2f},{r2[1]:.2f}] V[{r2[2]:.2f},{r2[3]:.2f}]"
            if uses_tex:
                add(label, "uv_range", same, f"UV の範囲が一致 U[{r2[0]:.2f},{r2[1]:.2f}] V[{r2[2]:.2f},{r2[3]:.2f}]", msg_ng)
            else:
                # テクスチャ無しの材質では UV は見た目に影響しない(ただし後から画像を貼る人のために元の UV が残っていると親切)
                key = f"{label}.uv_range"
                if same:
                    R.add(f"D.{key}", "PASS", f"UV の範囲が一致(テクスチャ無し) U[{r2[0]:.2f},{r2[1]:.2f}] V[{r2[2]:.2f},{r2[3]:.2f}]")
                else:
                    R.add(f"D.{key}", "INFO", "テクスチャ無しの材質なので UV は見た目に影響しない: " + msg_ng)
        # 4. 画像
        k1 = {tex_kind_v01(t) for t in a1["textures"]}
        k2 = set()
        for a in A2:
            for t, rm in zip(a["textures"], a["reports"]):
                if t is None:
                    k2.add("none")
                elif rm.get("baked"):
                    k2.add("baked")
                else:
                    k2.add("image:" + os.path.basename(t).lower())
        add(label, "texture", k1 == k2, f"使っている画像が一致 {sorted(k2)}", f"使っている画像が違う: v0.1={sorted(k1)} / v0.2={sorted(k2)}")
        # 画像の中身
        t1 = next((t for t in a1["textures"] if t), None)
        t2 = next((t for a in A2 for t in a["textures"] if t), None)
        if t1 and t2:
            i1, i2 = image_stats(t1), image_stats(t2)
            if i1 and i2:
                tol = 0.12 if ("baked" in k1 or "baked" in k2) else 0.02
                same_size = (i1[0], i1[1]) == (i2[0], i2[1]) or "baked" in k1 or "baked" in k2
                mean_ok = all(abs(x - y) <= tol for x, y in zip(i1[2], i2[2]))
                lvl_ok = same_size and mean_ok
                key = f"{label}.image_content"
                if lvl_ok:
                    R.add(f"D.{key}", "PASS", f"画像の中身が近い(大きさ {i2[0]}x{i2[1]}, 平均色 {np.round(i2[2], 2).tolist()})")
                else:
                    R.add(f"D.{key}", "WARN" if ("baked" in k1 or "baked" in k2) else "FAIL",
                          f"画像の中身が違う: v0.1 {i1[0]}x{i1[1]} 平均 {np.round(i1[2], 2).tolist()} / v0.2 {i2[0]}x{i2[1]} 平均 {np.round(i2[2], 2).tolist()}")
        # 5. 面の向き
        add(label, "face_orientation", orient2 >= 0.99, f"面の向きが正しい({orient2 * 100:.1f}%、v0.1 は {st1['orient'] * 100:.1f}%)",
            f"面の向きが逆の面が多い: v0.2 の正しい割合 {orient2 * 100:.1f}%(v0.1 は {st1['orient'] * 100:.1f}%)")
        # 6. 材質の値
        m1 = a1["mats"][0]
        diffs = []
        for a in A2:
            for pm in a["mats"]:
                if pm["double_sided"] != m1["double_sided"]:
                    diffs.append(f"両面表示 {m1['double_sided']}→{pm['double_sided']}")
                if pm["edge"] != m1["edge"]:
                    diffs.append(f"輪郭線 {m1['edge']}→{pm['edge']}")
                if abs(pm["diffuse"][3] - m1["diffuse"][3]) > 0.02:
                    diffs.append(f"alpha {m1['diffuse'][3]:.2f}→{pm['diffuse'][3]:.2f}")
                raw_ok = TL.near_rgb(pm["diffuse"], m1["diffuse"], 0.02)
                srgb_ok = TL.near_rgb(pm["diffuse"], [TL.srgb_encode(x) for x in m1["diffuse"][:3]], 0.03)
                if not (raw_ok or srgb_ok) and not (pm["texture"] >= 0 and m1["texture"] >= 0):
                    # 画像を貼る材質の diffuse(白など)は画像側に色があるので比べない
                    diffs.append(f"diffuse {tuple(round(x, 2) for x in m1['diffuse'][:3])}→{tuple(round(x, 2) for x in pm['diffuse'][:3])}")
                for k in ("specular", "ambient"):
                    if not TL.near_rgb(pm[k], m1[k], 0.02) and not (k == "ambient" and not raw_ok):
                        diffs.append(f"{k} {tuple(round(x, 2) for x in m1[k])}→{tuple(round(x, 2) for x in pm[k])}")
                if abs(pm["shininess"] - m1["shininess"]) > 0.01:
                    diffs.append(f"shininess {m1['shininess']}→{pm['shininess']}")
                for k in ("ground_shadow", "self_shadow_map", "self_shadow", "toon_shared", "sphere_mode"):
                    if pm[k] != m1[k]:
                        diffs.append(f"{k} {m1[k]}→{pm[k]}")
                if m1["toon_shared"] and pm["toon"] != m1["toon"]:
                    diffs.append(f"toon {m1['toon']}→{pm['toon']}")
                if (pm["toon"] < 0) != (m1["toon"] < 0) and not m1["toon_shared"]:
                    diffs.append(f"toon {m1['toon']}→{pm['toon']}")
                if (pm["sphere"] >= 0) != (m1["sphere"] >= 0):
                    diffs.append("sphere の有無")
        diffs = sorted(set(diffs))
        add(label, "material_values", not diffs, "材質の値(両面・輪郭線・色・影・トゥーン)が一致", "材質の値が違う: " + "; ".join(diffs[:6]))
    return R


def parse_args(argv=None):
    argv = sys.argv if argv is None else argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    p = argparse.ArgumentParser(prog="diff_vs_v01")
    p.add_argument("--v01-dir", required=True)
    p.add_argument("--v02-dir", required=True)
    p.add_argument("--grade", required=True)
    p.add_argument("--expected", default=os.path.join(_HERE, "expected_v2.json"))
    return p.parse_args(rest)


def main():
    a = parse_args()
    allowed = {}
    if os.path.isfile(a.expected):
        with open(a.expected, encoding="utf-8") as f:
            allowed = (json.load(f).get("diff_allowed") or {})
    R = run(os.path.abspath(a.v01_dir), os.path.abspath(a.v02_dir), allowed)
    R.print_report()
    R.save(a.grade)
    s = R.summary()
    print(f"[diff_vs_v01] PASS={s['PASS']} FAIL={s['FAIL']} WARN={s['WARN']} INFO={s['INFO']}")
    return 1 if s["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
