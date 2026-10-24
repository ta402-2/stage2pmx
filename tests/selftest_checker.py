# -*- coding: utf-8 -*-
"""
selftest_checker.py  --  「判定する側」自身のテスト(判定の判定)

check_pmx_v2.py が「本当に」悪い出力を悪いと言い、良い出力を良いと言えるかを確かめる。
stage2pmx 本体(B の変換・A の writer)が無くても動く: このファイルが自前で最小の PMX 2.0 ライターを持ち、
  ・「金の出力」(全部の約束を守った PMX + report.json + .blend 相当の正解)を作って、全項目 PASS になること
  ・そこから1箇所ずつ壊した出力(約40種類)で、狙った項目がちゃんと FAIL になること
を確認する。ここで使う PMX ライターは A の pmx_writer とは無関係(同じ間違いで同時に通るのを避けるため)。
さらに MMD Tools の reader と独立パーサの両方で金の出力が読めることも、check_pmx_v2 の中で確認される。

実行(Blender の中。画像の作成/読み込みに bpy を使う):
    blender -b --factory-startup -P tests/selftest_checker.py -- <作業フォルダ>
終了コード: 0=全部期待どおり、1=判定ミスがある
"""

import copy
import json
import math
import os
import shutil
import struct
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import s2p_scenelib as L  # noqa: E402
import s2p_testlib as TL  # noqa: E402
import check_pmx_v2 as K  # noqa: E402

SCALE = 12.5


# ---------------------------------------------------------------------------
# 最小の PMX 2.0 ライター(テスト専用。A の pmx_writer とは別実装)
# ---------------------------------------------------------------------------

def _txt(s, enc):
    b = s.encode(enc)
    return struct.pack("<i", len(b)) + b


def _idx(v, size, signed):
    f = {1: "b", 2: "h", 4: "i"}[size] if signed else {1: "B", 2: "H", 4: "I"}[size]
    return struct.pack("<" + f, int(v))


def write_pmx(path, M):
    """M: モデルの dict(下の build_model が作る形)。M['w'] で壊し方を指定できる"""
    w = M.get("w", {})
    enc = "utf-16-le" if w.get("enc_flag", 0) == 0 else "utf-8"
    nv = len(M["positions"])
    sizes = {
        "v": TL.expected_index_size(nv, False), "t": TL.expected_index_size(len(M["textures"]), True),
        "m": TL.expected_index_size(len(M["materials"]), True), "b": TL.expected_index_size(len(M["bones"]), True),
        "mo": TL.expected_index_size(len(M["morphs"]), True), "r": 1,
    }
    sizes.update(w.get("sizes", {}))
    auv = w.get("add_uv", 0)
    out = bytearray()
    out += b"PMX " + struct.pack("<f", w.get("version", 2.0)) + bytes([8, w.get("enc_flag", 0), auv, sizes["v"], sizes["t"], sizes["m"], sizes["b"], sizes["mo"], sizes["r"]])
    out += _txt(M["name"], enc) + _txt(M["name"], enc) + _txt(M.get("comment", ""), enc) + _txt("", enc)
    out += struct.pack("<i", nv)
    for i in range(nv):
        out += struct.pack("<3f", *M["positions"][i]) + struct.pack("<3f", *M["normals"][i]) + struct.pack("<2f", *M["uvs"][i])
        for _ in range(auv):
            out += struct.pack("<4f", 0, 0, 0, 0)
        wt = w.get("weight_type", {}).get(i, 0)
        out += bytes([wt])
        if wt == 0:
            out += _idx(M["bone_idx"][i], sizes["b"], True)
        elif wt == 1:
            out += _idx(M["bone_idx"][i], sizes["b"], True) * 2 + struct.pack("<f", 1.0)
        out += struct.pack("<f", 1.0)
    faces = np.asarray(M["faces"], dtype=np.int64).reshape(-1, 3)
    out += struct.pack("<i", len(faces) * 3)
    vdt = {1: "<u1", 2: "<u2", 4: "<u4"}[sizes["v"]]
    out += faces.astype(vdt).tobytes() if len(faces) else b""
    out += struct.pack("<i", len(M["textures"]))
    for t in M["textures"]:
        out += _txt(t, enc)
    out += struct.pack("<i", len(M["materials"]))
    for m in M["materials"]:
        out += _txt(m["name"], enc) + _txt(m.get("name_e", m["name"]), enc)
        out += struct.pack("<4f", *m["diffuse"]) + struct.pack("<3f", *m["specular"]) + struct.pack("<f", m["shininess"]) + struct.pack("<3f", *m["ambient"])
        fl = (1 if m["double_sided"] else 0) | 2 | 4 | 8 | (16 if m.get("edge") else 0)
        out += bytes([fl]) + struct.pack("<4f", *m["edge_color"]) + struct.pack("<f", m["edge_size"])
        out += _idx(m["texture"], sizes["t"], True) + _idx(-1, sizes["t"], True) + struct.pack("<b", 0)
        if m.get("toon_shared", False):
            out += bytes([1]) + struct.pack("<b", m.get("toon", 0))
        else:
            out += bytes([0]) + _idx(-1, sizes["t"], True)
        out += _txt(m.get("memo", ""), enc) + struct.pack("<i", m["index_count"])
    out += struct.pack("<i", len(M["bones"]))
    for b in M["bones"]:
        out += _txt(b["name"], enc) + _txt(b["name"], enc) + struct.pack("<3f", *b["position"]) + _idx(b["parent"], sizes["b"], True) + struct.pack("<i", 0)
        flags = 0x0002 | 0x0004 | 0x0008 | 0x0010
        if not b.get("movable", True):
            flags &= ~0x0004
        out += struct.pack("<H", flags) + struct.pack("<3f", 0, 1, 0)
    out += struct.pack("<i", len(M["morphs"]))
    for mo in M["morphs"]:
        out += _txt(mo["name"], enc) + _txt(mo["name"], enc) + struct.pack("<bb", mo["panel"], 8) + struct.pack("<i", len(mo["offsets"]))
        for o in mo["offsets"]:
            out += _idx(o["material"], sizes["m"], True) + struct.pack("<b", o["operation"])
            out += struct.pack("<4f", *o["diffuse"]) + struct.pack("<3f", *o["specular"]) + struct.pack("<f", o["shininess"]) + struct.pack("<3f", *o["ambient"])
            out += struct.pack("<4f", *o["edge_color"]) + struct.pack("<f", o["edge_size"])
            out += struct.pack("<4f", *o["texture_factor"]) + struct.pack("<4f", *o["sphere_factor"]) + struct.pack("<4f", *o["toon_factor"])
    out += struct.pack("<i", len(M["display"]))
    for d in M["display"]:
        out += _txt(d["name"], enc) + _txt(d["name"], enc) + bytes([1 if d["special"] else 0]) + struct.pack("<i", len(d["items"]))
        for t, i in d["items"]:
            out += bytes([t]) + (_idx(i, sizes["b"], True) if t == 0 else _idx(i, sizes["mo"], True))
    out += struct.pack("<i", 0) + struct.pack("<i", 0)      # 剛体・ジョイント 0
    out += w.get("trailing", b"")
    data = bytes(out)
    if w.get("truncate"):
        data = data[: len(data) - w["truncate"]]
    with open(path, "wb") as f:
        f.write(data)


# ---------------------------------------------------------------------------
# 金の出力の仕様
# ---------------------------------------------------------------------------

def mat(name, src, kind, texture=None, baked=False, alpha_mode="OPAQUE", diffuse=(0.5, 0.5, 0.5, 1.0), ds=True, boxes=()):
    return {"pmx_name": name, "src": src, "kind": kind, "texture": texture, "baked": baked, "alpha_mode": alpha_mode,
            "diffuse": diffuse, "ds": ds, "boxes": list(boxes)}


def golden_spec():
    return {
        "name": "golden",
        "parts": [
            {"name": "Floor", "origin": (0, 0, 0), "bone": "Floor", "morph": "Floor_hide", "materials": [
                mat("Floor_Floor_Tile", "Floor_Tile", "SIMPLE_IMAGE", "floor.png", diffuse=(1, 1, 1, 1), boxes=[((-4, -3, 0), (4, 3, 0.2))])]},
            {"name": "Glass", "origin": (6, 0, 0), "bone": "Glass", "morph": "Glass_hide", "materials": [
                mat("Glass_Glass_Blue", "Glass_Blue", "FLAT", None, alpha_mode="VALUE", diffuse=(0.6, 0.8, 1.0, 0.25), boxes=[((5, -1, 0), (7, -0.9, 2))])]},
            {"name": "Banner", "origin": (0, 5, 0), "bone": "Banner", "morph": "Banner_hide", "materials": [
                mat("Banner_Banner_Cut", "Banner_Cut", "SIMPLE_IMAGE", "banner.png", alpha_mode="IMAGE_ALPHA", diffuse=(1, 1, 1, 1), boxes=[((-1, 5, 1), (1, 5.05, 3))]),
                mat("Banner_Banner_Pole", "Banner_Pole", "FLAT", None, diffuse=(0.3, 0.3, 0.35, 1), boxes=[((-1.1, 5, 0), (-1.0, 5.1, 3))])]},
            {"name": "メインスクリーン左", "origin": (-5, 5, 2), "bone": "メインスクリー", "morph": "メイン_非表示", "materials": [
                mat("メイン_Metal_Baked", "Metal_Baked", "COMPLEX", "baked_metal.png", baked=True, diffuse=(1, 1, 1, 1), boxes=[((-6, 5, 2), (-4, 5.2, 4))]),
                mat("メイン_Lamp_Lens", "Lamp_Lens", "FLAT", None, diffuse=(1.0, 0.95, 0.8, 1), boxes=[((-6, 4.8, 2), (-5.8, 5, 2.2))])]},
            {"name": "Truss_Segment_Long_A", "origin": (2, -4, 1), "bone": "Truss_Segment_L", "morph": "Truss_A_hide", "materials": [
                mat("TrussA_Truss_Paint", "Truss_Paint", "FLAT", None, diffuse=(0.01, 0.01, 0.012, 1), boxes=[((2, -4, 1), (3, -3.9, 2))])]},
            {"name": "Truss_Segment_Long_B", "origin": (4, -4, 1), "bone": "Truss_Segmen_01", "morph": "Truss_B_hide", "materials": [
                mat("TrussB_Truss_Paint", "Truss_Paint", "FLAT", None, diffuse=(0.01, 0.01, 0.012, 1), boxes=[((4, -4, 1), (5, -3.9, 2))])]},
            {"name": "Cable_Bundle", "origin": (-3, -3, 0), "bone": "Cable_Bundle", "morph": "Cable_hide", "materials": [
                mat("Cable_Default", None, "NONE", None, diffuse=(0.8, 0.8, 0.8, 1), boxes=[((-3, -3, 0), (-2.9, -2, 0.1))])]},
            {"name": "Ghost_Panel", "origin": (8, 5, 0), "bone": "Ghost_Panel", "morph": "Ghost_hide", "materials": [
                mat("Ghost_Sign_Ghost", "Sign_Ghost", "FLAT", None, diffuse=(0.8, 0.8, 0.8, 1), boxes=[((8, 5, 0), (9, 5.05, 1))])]},
        ],
        "excluded": [{"object": "Draft_Layout_Box", "reason": "hidden"}, {"object": "Old_Stage_Mesh", "reason": "view_layer_excluded"},
                     {"object": "TestCam", "reason": "not_geometry"}, {"object": "TestSun", "reason": "not_geometry"}],
        "manual": ["マテリアル『Sign_Ghost』の画像 ghost_texture.png が見つかりませんでした。単色で書き出しました。"],
    }


RANK = {"OPAQUE": 0, "IMAGE_ALPHA": 1, "VALUE": 2}

FACES6 = [  # (outward normal, 4 corner offsets CCW seen from outside) in unit-box coords (0/1)
    ((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
    ((-1, 0, 0), [(0, 1, 0), (0, 0, 0), (0, 0, 1), (0, 1, 1)]),
    ((0, 1, 0), [(1, 1, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)]),
    ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
    ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
    ((0, 0, -1), [(0, 1, 0), (1, 1, 0), (1, 0, 0), (0, 0, 0)]),
]


def box_geometry(lo, hi):
    """戻り値: positions(24,3 PMX座標), normals, uvs, tris(12,3 ファイル順)"""
    P, N, U, T = [], [], [], []
    for n, corners in FACES6:
        base = len(P)
        for ci, c in enumerate(corners):
            x = lo[0] if c[0] == 0 else hi[0]
            y = lo[1] if c[1] == 0 else hi[1]
            z = lo[2] if c[2] == 0 else hi[2]
            P.append((x * SCALE, z * SCALE, y * SCALE))
            N.append((n[0], n[2], n[1]))
            u, v = [(0, 0), (1, 0), (1, 1), (0, 1)][ci]
            U.append((u, 1 - v))
        # Blender の反時計回り (0,1,2),(0,2,3) を、頂点順を反転して書く = (0,2,1),(0,3,2)
        T.append((base + 0, base + 2, base + 1))
        T.append((base + 0, base + 3, base + 2))
    return P, N, U, T


def build_model(spec, workdir):
    """spec から (M, report, oracle, manifest) を作る。画像ファイルも書く。"""
    scale = SCALE
    parts = spec["parts"]
    # 材質の並び: 不透明 → 画像アルファ → 半透明(同じ種類の中では出てきた順)
    flat_mats = []
    for pi, p in enumerate(parts):
        for m in p["materials"]:
            flat_mats.append((pi, m))
    flat_mats = sorted(enumerate(flat_mats), key=lambda t: (RANK[t[1][1]["alpha_mode"]], t[0]))
    flat_mats = [x[1] for x in flat_mats]

    positions, normals, uvs, bone_idx, faces = [], [], [], [], []
    mats_out, rep_mats = [], []
    tex_list = []
    texdir = os.path.join(workdir, "textures")
    os.makedirs(texdir, exist_ok=True)
    for pi, m in flat_mats:
        part = parts[pi]
        s_face = len(faces)
        for lo, hi in m["boxes"]:
            P, Nn, U, T = box_geometry(lo, hi)
            base = len(positions)
            positions += P
            normals += Nn
            uvs += U
            bone_idx += [1 + pi] * len(P)
            faces += [(a + base, b + base, c + base) for a, b, c in T]
        tex_index = -1
        if m["texture"]:
            tpath = "textures\\" + m["texture"]
            if tpath not in tex_list:
                tex_list.append(tpath)
            tex_index = tex_list.index(tpath)
        diffuse = m["diffuse"]
        if m["kind"] == "FLAT" and not m.get("raw_diffuse"):
            # 既定(flat_srgb=オン)の stage2pmx は、単色を sRGB(画面で見える値)に直して書く。正解の出力もそれに合わせる
            diffuse = tuple(TL.srgb_encode(c) for c in diffuse[:3]) + (diffuse[3],)
        mats_out.append({"name": m["pmx_name"], "diffuse": diffuse, "specular": (0.2, 0.2, 0.2), "shininess": 5.0,
                         "ambient": tuple(c * 0.5 for c in diffuse[:3]), "double_sided": m["ds"], "edge": False,
                         "edge_color": (0, 0, 0, 1), "edge_size": 1.0, "texture": tex_index, "toon_shared": False,
                         "index_count": (len(faces) - s_face) * 3, "memo": ""})
        rep_mats.append({"pmx_file": "golden.pmx", "pmx_index": len(mats_out) - 1, "pmx_name": m["pmx_name"], "part": part["name"],
                         "source_material": m["src"], "kind": m["kind"], "texture": m["texture"], "baked": m["baked"],
                         "alpha_mode": m["alpha_mode"], "face_count": len(faces) - s_face})
    # 画像ファイル
    imgs = {"floor.png": L.tex_checker(32, 32, 4, (0.2, 0.2, 0.3), (0.5, 0.5, 0.6)), "banner.png": L.tex_banner_rgba(32, 48, (0.9, 0.1, 0.2)),
            "baked_metal.png": L.tex_gradient(32, 32, (0.7, 0.7, 0.8), (0.2, 0.2, 0.25))}
    for name in {m["texture"] for _, m in flat_mats if m["texture"]}:
        L.make_image_file(name, imgs[name], os.path.join(texdir, name))
    def _stat(arr):
        rgb = arr[..., :3].reshape(-1, 3)
        return {"image_size": [int(arr.shape[1]), int(arr.shape[0])], "image_mean": [float(x) for x in rgb.mean(axis=0)], "image_mean_tol": 0.03}
    # ボーン
    bones = [{"name": "全ての親", "position": (0, 0, 0), "parent": -1}]
    for p in parts:
        o = p["origin"]
        bones.append({"name": p["bone"], "position": (o[0] * scale, o[2] * scale, o[1] * scale), "parent": 0})
    # モーフ
    morphs = []
    for pi, p in enumerate(parts):
        offs = []
        for mi, (pj, m) in enumerate(flat_mats):
            if pj == pi:
                offs.append({"material": mi, "operation": 0, "diffuse": (1, 1, 1, 0), "specular": (1, 1, 1), "shininess": 1.0, "ambient": (1, 1, 1),
                             "edge_color": (1, 1, 1, 0), "edge_size": 0.0, "texture_factor": (1, 1, 1, 1), "sphere_factor": (1, 1, 1, 1), "toon_factor": (1, 1, 1, 1)})
        morphs.append({"name": p["morph"], "panel": 4, "offsets": offs})
    display = [{"name": "Root", "special": True, "items": [(0, 0)]},
               {"name": "表情", "special": True, "items": [(1, i) for i in range(len(morphs))]},
               {"name": "パーツ", "special": False, "items": [(0, 1 + i) for i in range(len(parts))]}]
    M = {"name": "golden", "positions": positions, "normals": normals, "uvs": uvs, "bone_idx": bone_idx, "faces": faces, "textures": tex_list,
         "materials": mats_out, "bones": bones, "morphs": morphs, "display": display, "w": {}}

    # report.json
    rep_parts = []
    for pi, p in enumerate(parts):
        vc = sum(24 * len(m["boxes"]) for m in p["materials"])
        rep_parts.append({"name": p["name"], "pmx_file": "golden.pmx", "bone_index": 1 + pi, "morph_index": pi, "source_objects": [p["name"]], "vertex_count": vc})
    report = {
        "version": "0.2.0", "ok": True, "mode": "convert", "blend": "golden.blend", "out_dir": workdir, "pmx_files": ["golden.pmx"], "elapsed_sec": 1.5,
        "counts": {"vertices": len(positions), "faces": len(faces), "materials": len(mats_out), "textures": len(tex_list), "bones": len(bones), "morphs": len(morphs)},
        "parts": rep_parts, "materials": rep_mats, "excluded": copy.deepcopy(spec["excluded"]), "auto_fixed": ["Truss_Segment_Long_A のカーブをメッシュに変換しました"],
        "warnings": [], "manual": list(spec["manual"]), "readback": {"ok": True, "problems": []}, "previews": {"before": None, "after": None},
    }
    # .blend 相当の正解(oracle)
    records = []
    owners = {}
    for pi, m in flat_mats:
        for lo, hi in m["boxes"]:
            records.append({"owner": parts[pi]["name"], "root": parts[pi]["name"], "obj": parts[pi]["name"], "is_instance": False,
                            "material": m["src"], "tris": 12, "bbox_min": list(lo), "bbox_max": list(hi)})
            owners[parts[pi]["name"]] = parts[pi]["name"]
    oracle = {"records": records, "owners": owners, "excluded": {}, "not_geometry": ["TestCam", "TestSun"],
              "root_collection": {p["name"]: "Coll" for p in parts}, "origins": {p["name"]: list(p["origin"]) for p in parts}}
    manifest = {
        "scene": "realistic",
        "materials": {
            "Floor_Tile": dict({"kind": "SIMPLE_IMAGE", "texture": "floor.png", "baked": False, "alpha_mode": "OPAQUE", "double_sided": True}, **_stat(imgs["floor.png"])),
            "Glass_Blue": {"kind": "FLAT", "baked": False, "alpha_mode": "VALUE", "alpha_value": 0.25, "flat_color": [0.6, 0.8, 1.0], "double_sided": True},
            "Banner_Cut": dict({"kind": "SIMPLE_IMAGE", "texture": "banner.png", "alpha_mode": "IMAGE_ALPHA", "double_sided": True}, **_stat(imgs["banner.png"])),
            "Banner_Pole": {"kind": "FLAT", "baked": False, "flat_color": [0.3, 0.3, 0.35]},
            "Metal_Baked": {"kind": "COMPLEX", "baked": True, "must_texture": True, "alpha_mode": "OPAQUE", "image_nonflat": True},
            "Lamp_Lens": {"kind": "FLAT", "flat_color": [1.0, 0.95, 0.8]},
            "Truss_Paint": {"kind": "FLAT", "flat_color": [0.01, 0.01, 0.012]},
            "Sign_Ghost": {"kind": "FLAT", "grey_ok": True, "texture": None, "expect_manual": True},
        },
        "hidden": {"Draft_Layout_Box": {"reasons": ["hidden"], "level": "must"}, "Old_Stage_Mesh": {"reasons": ["view_layer_excluded"], "level": "should"}},
        "not_geometry": ["TestCam", "TestSun"], "must_not_materials": ["Draft_Mat_Red"], "expect_manual": ["Sign_Ghost"],
        "names": {"long_same_prefix": ["Truss_Segment_Long_A", "Truss_Segment_Long_B"], "japanese_over_15bytes": ["メインスクリーン左"]},
    }
    return M, report, oracle, manifest


# ---------------------------------------------------------------------------
# 実行と判定
# ---------------------------------------------------------------------------

def run_checks(workdir, M, report, oracle, manifest, files_hook=None, scene="realistic", expected=None, options=None):
    pmx_path = os.path.join(workdir, "golden.pmx")
    write_pmx(pmx_path, M)
    with open(os.path.join(workdir, "変換レポート.txt"), "w", encoding="utf-8-sig") as f:
        f.write("stage2pmx 変換レポート\n金の出力(selftest)\n")
    with open(os.path.join(workdir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False)
    if files_hook:
        files_hook(workdir, pmx_path)
    C = K.Ctx()
    C.scene = scene
    C.out_dir = workdir
    C.report = report
    C.oracle = oracle
    C.origins = oracle["origins"]
    C.manifest = manifest
    C.expected = expected
    C.require_a_reader = True
    C.image_loader = K.make_image_loader()
    C.options["bake_size"] = 32          # 金の出力のベイク画像は 32x32
    if options:
        C.options.update(options)
    K.run_all(C)
    return C


def fresh(workdir_root, tag, spec=None):
    wd = os.path.join(workdir_root, tag)
    if os.path.isdir(wd):
        shutil.rmtree(wd)
    os.makedirs(wd)
    spec = spec or golden_spec()
    return wd, spec


def mutations():
    """(id, 説明, spec_hook, model_hook, report_hook, files_hook, oracle_hook, 期待するFAILの項目ID(全部FAILになること))"""
    ms = []

    def add(mid, desc, fails, spec=None, model=None, report=None, files=None, oracle=None, manifest=None, options=None, warn=()):
        ms.append(dict(id=mid, desc=desc, fails=set(fails), spec=spec, model=model, report=report, files=files, oracle=oracle, manifest=manifest, options=options, warn=set(warn)))

    # --- 形式 ---
    add("bone_name_16bytes", "ボーン名が cp932 で 16 バイト", {"S08.bone_names"}, model=lambda M: M["bones"][1].update(name="Truss_Segment_LO"))
    add("bone_name_duplicate", "ボーン名が重複", {"S08.bone_names"}, model=lambda M: M["bones"][2].update(name=M["bones"][1]["name"]))
    add("bone_name_unencodable", "ボーン名に cp932 で書けない文字(絵文字)", {"S08.bone_names"}, model=lambda M: M["bones"][1].update(name="Lamp_😀"))
    add("bone0_not_root", "bones[0] が '全ての親' ではない", {"S08.bones_structure"}, model=lambda M: M["bones"][0].update(name="センター"))
    add("morph_name_duplicate", "モーフ名が重複", {"S09.morph_names"}, model=lambda M: M["morphs"][1].update(name=M["morphs"][0]["name"]))
    add("morph_name_long", "モーフ名が cp932 で 15 バイト超", {"S09.morph_names"}, model=lambda M: M["morphs"][0].update(name="非表示_非表示_非表示"))
    add("no_root_frame", "表示枠の先頭が Root ではない", {"S10.display_frames"}, model=lambda M: M["display"][0].update(name="ルート"))
    add("morph_not_in_frame", "表情枠にモーフが入っていない", {"S10.display_frames"}, model=lambda M: M["display"][1].update(items=M["display"][1]["items"][:-1]))
    add("bone_not_in_frame", "ボーンがどの枠にも入っていない", {"S10.display_frames"}, model=lambda M: M["display"][2].update(items=M["display"][2]["items"][:-1]))
    add("texture_slash", "テクスチャのパス区切りが '/'", {"S11.textures"}, model=lambda M: M["textures"].__setitem__(0, M["textures"][0].replace("\\", "/")))
    add("texture_absolute", "テクスチャが絶対パス", {"S11.textures"}, model=lambda M: M["textures"].__setitem__(0, "C:\\temp\\floor.png"))
    add("texture_missing_file", "テクスチャのファイルが無い", {"S11.textures"}, files=lambda wd, p: os.remove(os.path.join(wd, "textures", "floor.png")))
    add("texture_ext_webp", "テクスチャの拡張子が MMD で読めない(.webp)", {"S11.textures"}, model=lambda M: M["textures"].__setitem__(0, "textures\\floor.webp"))
    add("texture_empty_file", "テクスチャのファイルが空", {"S11.textures"}, files=lambda wd, p: open(os.path.join(wd, "textures", "floor.png"), "wb").close())
    add("face_out_of_range", "面が範囲外の頂点を参照", {"S06.faces"}, model=lambda M: M["faces"].__setitem__(0, (0, 1, len(M["positions"]) + 5)),
        options=None)
    add("faces_vs_material_counts", "材質の面数の合計が全体と合わない", {"S06.faces"}, model=lambda M: M["materials"][0].update(index_count=M["materials"][0]["index_count"] + 3))
    add("non_bdef1", "BDEF1 以外の頂点がある", {"S01.parse"}, model=lambda M: M["w"].update(weight_type={3: 1}))
    add("version_21", "PMX バージョンが 2.1", {"S02.header"}, model=lambda M: M["w"].update(version=2.1))
    add("encoding_utf8", "文字コードが UTF-8", {"S02.header"}, model=lambda M: M["w"].update(enc_flag=1))
    add("additional_uv", "追加UV が 1", {"S02.header"}, model=lambda M: M["w"].update(add_uv=1))
    add("trailing_bytes", "ファイル末尾に余分なバイト", {"S05.eof"}, model=lambda M: M["w"].update(trailing=b"\x00\x01\x02"))
    add("truncated_file", "ファイルが途中で切れている", {"S01.parse"}, model=lambda M: M["w"].update(truncate=40))
    add("index_size_not_minimal", "インデックスサイズが必要最小でない(読めるが WARN)", set(), model=lambda M: M["w"].update(sizes={"t": 2, "m": 2}))
    add("nan_position", "座標に NaN", {"S07.numeric"}, model=lambda M: M["positions"].__setitem__(5, (float("nan"), 0, 0)))
    add("normal_not_unit", "法線が正規化されていない", {"S07.numeric"}, model=lambda M: [M["normals"].__setitem__(i, (0, 3, 0)) for i in range(len(M["normals"]))])
    add("bone_index_out_of_range", "頂点のボーン番号が範囲外", {"S04.bdef1"}, model=lambda M: M["bone_idx"].__setitem__(2, 99))
    add("edge_on", "輪郭線がオン", {"S12.edge_off"}, model=lambda M: M["materials"][0].update(edge=True))
    add("diffuse_out_of_range", "diffuse が 0〜1 の外", {"S12.material_values"}, model=lambda M: M["materials"][0].update(diffuse=(2.0, 1, 1, 1)))
    add("face_orientation_flipped", "面の向きが反転(1材質)", {"S14.face_orientation"},
        model=lambda M: _flip_material_faces(M, 0))

    # --- report と PMX ---
    add("report_counts", "counts が PMX と違う", {"R02.counts"}, report=lambda r: r["counts"].update(vertices=r["counts"]["vertices"] + 1))
    add("report_face_count", "materials[].face_count が違う", {"R02.materials"}, report=lambda r: r["materials"][0].update(face_count=r["materials"][0]["face_count"] + 1))
    add("report_texture_mismatch", "materials[].texture が PMX と違う", {"R02.materials"}, report=lambda r: r["materials"][0].update(texture="other.png"))
    add("report_missing_material", "report.materials に載っていない PMX 材質", {"R02.materials"}, report=lambda r: r["materials"].pop())
    add("report_baked_no_texture", "baked=true なのにテクスチャ無し", {"R02.materials"}, report=lambda r: r["materials"][1].update(baked=True))
    add("report_readback_ng", "readback.ok = false", {"R01.readback"}, report=lambda r: r["readback"].update(ok=False, problems=["x"]))
    add("report_version", "version が 0.2.0 でない", {"R01.version"}, report=lambda r: r.update(version="0.1.0"))
    add("report_missing_key", "必須項目が無い", {"R01.schema"}, report=lambda r: r.pop("previews"))
    add("report_bad_reason", "excluded の reason が不正", {"R01.excluded_schema"}, report=lambda r: r["excluded"][0].update(reason="whatever"))
    add("alpha_opaque_but_translucent", "OPAQUE なのに diffuse alpha < 1", {"R05.alpha_consistency"}, report=lambda r: _set_mode(r, "Floor_Tile", "VALUE"))
    add("alpha_image_without_texture", "IMAGE_ALPHA なのにテクスチャ無し", {"R05.alpha_consistency"}, report=lambda r: _set_mode(r, "Truss_Paint", "IMAGE_ALPHA"))
    add("material_order_violation", "半透明が不透明より前に来る", {"R04.material_order"}, model=lambda M: _swap_materials(M, 0, -1), report=lambda r: None)

    # --- パーツ / ボーン / モーフ ---
    add("vertices_on_bone0", "パーツの頂点がパーツのボーンに付いていない", {"P02.vertex_owner"}, model=lambda M: [M["bone_idx"].__setitem__(i, 0) for i in range(24)])
    add("part_vertex_count", "パーツの vertex_count が違う", {"P03.part_vertex_counts"}, report=lambda r: r["parts"][0].update(vertex_count=r["parts"][0]["vertex_count"] + 1))
    add("duplicate_part_bone", "2つのパーツが同じボーン", {"P01.part_bones"}, report=lambda r: r["parts"][1].update(bone_index=r["parts"][0]["bone_index"]))
    add("bone_position_wrong", "ボーン位置がパーツの原点でない", {"P01.bone_position"}, model=lambda M: M["bones"][1].update(position=(99, 99, 99)))
    add("bone_not_movable", "パーツのボーンが移動できない", {"P01.part_bones"}, model=lambda M: M["bones"][1].update(movable=False))
    add("morph_missing_material", "モーフの対象材質が足りない", {"P04.part_morphs"}, model=lambda M: M["morphs"][2]["offsets"].pop())
    add("morph_alpha_not_zero", "モーフが diffuse アルファを 0 倍していない", {"P04.part_morphs"}, model=lambda M: M["morphs"][0]["offsets"][0].update(diffuse=(1, 1, 1, 1)))
    add("morph_edge_not_zero", "モーフがエッジを 0 倍していない", {"P04.part_morphs"}, model=lambda M: M["morphs"][0]["offsets"][0].update(edge_color=(1, 1, 1, 1), edge_size=1.0))
    add("morph_add_not_mult", "モーフが乗算ではなく加算", {"P04.part_morphs"}, model=lambda M: M["morphs"][0]["offsets"][0].update(operation=1))
    add("morph_panel_wrong", "モーフのパネルが「その他」でない", {"P04.part_morphs"}, model=lambda M: M["morphs"][0].update(panel=3))
    add("morph_wrong_part", "モーフが別のパーツの材質を隠す", {"P04.part_morphs"}, model=lambda M: M["morphs"][0]["offsets"][0].update(material=M["morphs"][1]["offsets"][0]["material"]))
    add("report_morph_index_bad", "morph_index が無効", {"P04.part_morphs"}, report=lambda r: r["parts"][0].update(morph_index=99))

    # --- 中身(.blend との突き合わせ) ---
    add("missing_object_in_pmx", ".blend にあるオブジェクトが PMX から消えた(三角形が足りない)", {"G01.total_triangles", "G02.material_triangles", "G04.objects_in_parts"},
        oracle=lambda o: o["records"].append({"owner": "Lost_Object", "root": "Lost_Object", "obj": "Lost_Object", "is_instance": False, "material": "Floor_Tile", "tris": 12,
                                              "bbox_min": [20, 20, 0], "bbox_max": [21, 21, 1]}))
    add("shifted_geometry", "位置がずれている(1材質)", {"G03.material_bbox", "G06.part_bbox"}, model=lambda M: _shift_material(M, 0, 5.0))
    add("extra_material_in_pmx", ".blend に見えていない材質が PMX に出ている", {"G02.material_triangles"}, oracle=lambda o: o["records"].pop(0))
    add("hidden_draft_leaked", "隠した下書きの材質が出ている", {"X04.no_draft_materials"}, report=lambda r: r["materials"][1].update(source_material="Draft_Mat_Red"))
    add("hidden_in_parts", "隠した下書きがパーツに入っている", {"X02.hidden_not_in_parts"}, report=lambda r: r["parts"][0]["source_objects"].append("Draft_Layout_Box"))
    add("excluded_missing", "excluded に隠した下書きが載っていない", {"X01.excluded_must"}, report=lambda r: r["excluded"].pop(0))
    add("excluded_wrong_reason", "excluded の理由が違う", {"X01.excluded_must"}, report=lambda r: r["excluded"][0].update(reason="render_disabled"))
    add("manual_missing", "見つからない画像が「手作業が必要」に載っていない", {"X06.manual_expected"}, report=lambda r: r["manual"].clear())
    add("gray_substitute", "意図していない灰色の代用", {"X05.no_gray_substitute", "M.Truss_Paint"},
        spec=lambda s: s["parts"][4]["materials"][0].update(diffuse=(0.8, 0.8, 0.8, 1), raw_diffuse=True))
    add("texture_wrong_image", "別の画像が貼られている", {"M.Floor_Tile"}, spec=lambda s: s["parts"][0]["materials"][0].update(texture="banner.png"),
        report=None)
    add("flat_color_wrong", "単色の色が違う", {"M.Banner_Pole"}, spec=lambda s: s["parts"][2]["materials"][1].update(diffuse=(0.9, 0.1, 0.1, 1)))
    add("baked_missing", "ベイクすべき材質が単色になっている", {"M.Metal_Baked"},
        spec=lambda s: s["parts"][3]["materials"][0].update(texture=None, baked=False, kind="FLAT", diffuse=(0.3, 0.3, 0.3, 1)))
    add("part_missing", "パーツが足りない(オブジェクトがどのパーツにも入っていない)", {"G04.objects_in_parts"}, report=lambda r: r["parts"][0].update(name="Other", source_objects=["Other"]))
    def _write_img(wd, name, arr):
        L.make_image_file(name, arr, os.path.join(wd, "textures", name))

    add("no_report_txt", "変換レポート.txt が無い", {"R03.output_layout"}, files=lambda wd, p: os.remove(os.path.join(wd, "変換レポート.txt")))
    add("report_txt_not_utf8", "変換レポート.txt が UTF-8 でない(cp932)", {"R03.output_layout"},
        files=lambda wd, p: open(os.path.join(wd, "変換レポート.txt"), "wb").write("変換レポート\n日本語".encode("cp932")))
    add("no_textures_dir", "textures フォルダが無い", {"R03.output_layout", "S11.textures"}, files=lambda wd, p: shutil.rmtree(os.path.join(wd, "textures")))
    add("texture_content_wrong", "テクスチャの中身が元と違う(色が変わった)", {"M.Floor_Tile"},
        files=lambda wd, p: _write_img(wd, "floor.png", L.tex_solid(32, 32, (0.0, 0.0, 0.0))))
    add("texture_size_wrong", "テクスチャの大きさが元と違う", {"M.Floor_Tile"},
        files=lambda wd, p: _write_img(wd, "floor.png", L.tex_checker(16, 16, 4, (0.2, 0.2, 0.3), (0.5, 0.5, 0.6))))
    add("baked_texture_flat", "ベイクした画像が一色", {"M.Metal_Baked"},
        files=lambda wd, p: _write_img(wd, "baked_metal.png", L.tex_solid(32, 32, (0.5, 0.5, 0.5))))
    add("baked_size_wrong", "ベイク画像の大きさがベイクの解像度と違う", {"M.Metal_Baked"},
        files=lambda wd, p: _write_img(wd, "baked_metal.png", L.tex_gradient(16, 16, (0.7, 0.7, 0.8), (0.2, 0.2, 0.25))))
    add("source_material_suffix", "source_material が複製名(.001付き)でも元の名前として扱い、警告する", set(),
        report=lambda r: r["materials"][0].update(source_material=r["materials"][0]["source_material"] + ".001"), warn={"R02.source_material_suffix"})
    add("long_names_collide", "長い同名接頭辞が切り詰めで衝突", {"S08.bone_names", "N.long_same_prefix_unique"}, model=lambda M: M["bones"].__setitem__(6, dict(M["bones"][6], name=M["bones"][5]["name"])))
    return ms


def _set_mode(r, src, mode):
    for m in r["materials"]:
        if m["source_material"] == src:
            m["alpha_mode"] = mode


def _flip_material_faces(M, mi):
    s = sum(x["index_count"] for x in M["materials"][:mi]) // 3
    e = s + M["materials"][mi]["index_count"] // 3
    for i in range(s, e):
        a, b, c = M["faces"][i]
        M["faces"][i] = (a, c, b)


def _shift_material(M, mi, dx):
    s = sum(x["index_count"] for x in M["materials"][:mi]) // 3
    e = s + M["materials"][mi]["index_count"] // 3
    vs = {v for i in range(s, e) for v in M["faces"][i]}
    for v in vs:
        x, y, z = M["positions"][v]
        M["positions"][v] = (x + dx * SCALE, y, z)


def _swap_materials(M, i, j):
    """PMX の材質 i と j の順序だけを入れ替える(面の並びも入れ替える)。report.materials は触らない=ずれる。
    ここでは「半透明が不透明より前」を作りたいので、report 側も合わせて入れ替える(別途)"""
    n = len(M["materials"])
    j = j % n
    counts = [m["index_count"] // 3 for m in M["materials"]]
    starts = [sum(counts[:k]) for k in range(n)]
    chunks = [M["faces"][starts[k]:starts[k] + counts[k]] for k in range(n)]
    order = list(range(n))
    order[i], order[j] = order[j], order[i]
    newfaces, newmats = [], []
    for k in order:
        newfaces += chunks[k]
        newmats.append(M["materials"][k])
    M["faces"][:] = newfaces
    M["materials"][:] = newmats
    # morph の material 番号を付け替え
    remap = {old: new for new, old in enumerate(order)}
    for mo in M["morphs"]:
        for o in mo["offsets"]:
            o["material"] = remap[o["material"]]
    M["_remap"] = remap


def main():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    root = os.path.abspath(rest[0]) if rest else os.path.abspath("selftest_work")
    os.makedirs(root, exist_ok=True)
    bad = []
    log = []

    # 1. 金の出力 → 全部 PASS(FAIL 0)
    wd, spec = fresh(root, "golden")
    M, report, oracle, manifest = build_model(spec, wd)
    C = run_checks(wd, M, report, oracle, manifest)
    s = C.R.summary()
    print(f"[selftest] golden(realistic経路): {s}")
    if s["FAIL"]:
        bad.append("golden: FAIL が出た")
        C.R.print_report(show=("FAIL",))
    warns = [it for it in C.R.items if it["status"] == "WARN"]
    for it in warns:
        print(f"    (golden の WARN) {it['id']}: {it['message']}")
    if warns:
        bad.append("golden: WARN が出た(金の出力は WARN も出さないはず)")
    if s["PASS"] < 60:
        bad.append(f"golden: PASS 数が少なすぎる({s['PASS']})")
    log.append({"id": "golden", "summary": s})

    # 2. 金の出力(test_stage 経路: expected_v2.json 形式の小さな期待)
    exp = {"options": {}, "parts": [p["name"] for p in spec["parts"]], "cases": {
        "C_floor": {"part": "Floor", "source_objects_in_part": ["Floor"], "materials": {"Floor_Tile": {"kind": "SIMPLE_IMAGE", "texture": "floor.png", "baked": False, "alpha_mode": "OPAQUE", "double_sided": True, "edge": False}}},
        "C_glass": {"part": "Glass", "materials": {"Glass_Blue": {"kind": "FLAT", "texture": None, "alpha_mode": "VALUE", "alpha_value": 0.25, "flat_color": [0.6, 0.8, 1.0]}}},
        "C_hidden": {"excluded": {"Draft_Layout_Box": {"reasons": ["hidden"], "level": "must"}}, "must_not_materials": ["Draft_Mat_Red"]},
        "C_cam": {"not_geometry": ["TestCam", "TestSun"]},
        "C_ghost": {"part": "Ghost_Panel", "materials": {"Sign_Ghost": {"kind": "FLAT", "texture": None, "grey_ok": True}}, "must_report": {"manual": ["Sign_Ghost"]}},
        "C_bbox": {"part": "Truss_Segment_Long_A", "materials": {"Truss_Paint": {"kind": "FLAT", "flat_color": [0.01, 0.01, 0.012]}},
                   "geometry": {"Truss_Paint": {"bbox_pmx": {"min": [25.0, 12.5, -50.0], "max": [62.5, 25.0, -48.75]}, "tolerance": 0.05}}},
    }}
    wd, spec = fresh(root, "golden_ts")
    M, report, oracle, manifest = build_model(spec, wd)
    C = run_checks(wd, M, report, oracle, manifest, scene="test_stage", expected=exp)
    s = C.R.summary()
    print(f"[selftest] golden(test_stage経路): {s}")
    if s["FAIL"]:
        bad.append("golden_ts: FAIL が出た")
        C.R.print_report(show=("FAIL",))
    if C.R.has("T00.parts_set", "PASS") is False:
        bad.append("golden_ts: T00.parts_set が PASS でない")

    # 3. 壊した出力 → 狙った項目が FAIL
    n_ok = 0
    ms = mutations()
    for mu in ms:
        wd, spec = fresh(root, "mut_" + mu["id"])
        if mu["spec"]:
            mu["spec"](spec)
        M, report, oracle, manifest = build_model(spec, wd)
        if mu["model"]:
            mu["model"](M)
        if mu["report"]:
            mu["report"](report)
        if mu["oracle"]:
            mu["oracle"](oracle)
        if mu["id"] == "material_order_violation":
            # M の材質を入れ替えたので、report 側も同じ入れ替えに合わせる(PMX と report は整合、順序だけが規約違反)
            remap = M.pop("_remap")
            for rm in report["materials"]:
                rm["pmx_index"] = remap[rm["pmx_index"]]
        try:
            C = run_checks(wd, M, report, oracle, manifest, files_hook=mu["files"], options=mu["options"])
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{mu['id']}: チェック中に例外 {type(exc).__name__}: {exc}")
            print(f"[selftest][ERR ] {mu['id']}: 例外 {type(exc).__name__}: {exc}")
            continue
        failed = set(C.R.failed_ids())
        want = mu["fails"]
        miss = sorted(want - failed)
        if mu["id"] == "index_size_not_minimal":
            ok = C.R.has("S03.index_sizes_minimal", "WARN") and not failed
            note = "WARN 出る/FAIL なし"
        elif mu["warn"]:
            ok = all(C.R.has(w, "WARN") for w in mu["warn"]) and not failed
            note = f"WARN {sorted(mu['warn'])} が出る/FAIL なし"
        else:
            ok = not miss
            note = f"狙い {sorted(want)}"
        print(f"[selftest][{'ok  ' if ok else 'MISS'}] {mu['id']}: {mu['desc']}  → {note}" + ("" if ok else f"  見逃し={miss} 実際のFAIL={sorted(failed)}"))
        if ok:
            n_ok += 1
        else:
            bad.append(f"{mu['id']}: 狙いの項目 {miss} が FAIL にならなかった(実際: {sorted(failed)})")
        log.append({"id": mu["id"], "ok": ok, "want": sorted(want), "failed": sorted(failed)})

    with open(os.path.join(root, "selftest_result.json"), "w", encoding="utf-8") as f:
        json.dump({"mutations": len(ms), "detected": n_ok, "problems": bad, "log": log}, f, ensure_ascii=False, indent=2)
    print(f"[selftest] 壊した出力 {len(ms)} 種のうち {n_ok} 種を正しく検出")
    if bad:
        print("[selftest] NG:")
        for b in bad:
            print("  - " + b)
        return 1
    print("[selftest] ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
