# -*- coding: utf-8 -*-
"""
check_pmx_v2.py  --  v0.2 の出力(PMX + report.json)を、一発で判定する。

実行(Blender の中。--factory-startup。MMD Tools は使わない=この中で「答え合わせ」にだけ読み込む):
    blender -b --factory-startup -P tests/check_pmx_v2.py -- \
        --scene test_stage|realistic|big  --out-dir <変換の出力フォルダ> --blend <元の.blend> \
        [--expected tests/expected_v2.json] [--manifest <realistic_stage.manifest.json>] \
        --grade <判定JSONの保存先> [--require-a-reader] [--skip-oracle-reader] [--options '{"part_bones":false}']

判定は3層:
  1. 形式   … PMX 2.0 として正しいか(独立パーサ parse_pmx_raw で末尾まで厳密に読む)、A の pmx_reader と
              MMD Tools の reader の両方で読めて、値が一致するか
  2. 契約   … report.json と PMX の整合、パーツ/ボーン/モーフ/表示枠/材質順/テクスチャ/名前(cp932で15バイト以内)
  3. 中身   … 元の .blend を depsgraph で直接なめた「正解」(s2p_oracle)と、PMX の三角形数・位置・向きが合うか。
              期待(expected_v2.json / manifest)との突き合わせ

終了コード: FAIL が1つでもあれば 1。
"""

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import s2p_testlib as TL  # noqa: E402

MMD_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tga", ".dds"}
REASONS = {"hidden", "render_disabled", "camera_invisible", "holdout", "emitter_hidden", "volume_only", "view_layer_excluded", "hair_curves", "unsupported_type", "not_geometry"}
ALPHA_RANK = {"OPAQUE": 0, "IMAGE_ALPHA": 1, "VALUE": 2}
GRAY = (0.8, 0.8, 0.8)
SUFFIX_RE = re.compile(r"\.\d{3}$")
ORACLE_READER_MAX_VERTICES = 400_000     # これを超える PMX は MMD Tools の reader(純Python)が重すぎるので省略


def base_name(n):
    return SUFFIX_RE.sub("", n or "")


def names_match(a, b):
    return a == b or base_name(a) == base_name(b)


# ---------------------------------------------------------------------------
# PMX ファイルの入れ物
# ---------------------------------------------------------------------------

class PmxFile:
    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path)
        self.dir = os.path.dirname(os.path.abspath(path))
        self.raw = None
        self.common = None
        self.err = None
        self._ranges = None

    def load_raw(self):
        try:
            self.raw = TL.parse_pmx_raw(self.path)
            self.common = TL.raw_to_common(self.raw, self.path)
        except (TL.RawPmxError, OSError, struct_error()) as exc:
            self.err = str(exc)
        return self.err is None

    @property
    def materials(self):
        return self.common["materials"]

    @property
    def ranges(self):
        if self._ranges is None:
            self._ranges = TL.material_face_ranges(self.materials)
        return self._ranges

    def mat_faces(self, i):
        s, e = self.ranges[i]
        return self.raw["faces"][s:e]

    def mat_vertex_ids(self, i):
        f = self.mat_faces(i)
        return np.unique(f) if len(f) else np.array([], dtype=np.int64)

    def mat_bbox(self, i):
        v = self.mat_vertex_ids(i)
        if len(v) == 0:
            return None
        p = self.raw["positions"][v]
        return p.min(axis=0).astype(float), p.max(axis=0).astype(float)

    def tex_name(self, i):
        t = self.materials[i]["texture"]
        if t is None or t < 0 or t >= len(self.raw["textures"]):
            return None
        return self.raw["textures"][t]


def struct_error():
    import struct
    return struct.error


# ---------------------------------------------------------------------------
# 文脈
# ---------------------------------------------------------------------------

class Ctx:
    def __init__(self):
        self.R = TL.Results("check_pmx_v2")
        self.report = {}
        self.out_dir = ""
        self.files = []          # PmxFile
        self.options = {"scale": 12.5, "part_bones": True, "part_morphs": True, "edge": False, "include_hidden": False,
                        "bake": True, "bake_size": 1024, "bake_detail_cm": 1.0, "bake_lighting": False, "flat_srgb": True, "part_group": "auto", "split": False}
        self.scene = "test_stage"
        self.oracle = None       # s2p_oracle.compute_expected の結果(または同じ形の dict)
        self.expected = None     # expected_v2.json
        self.manifest = None     # realistic manifest
        self.origins = {}
        self.image_cache = {}
        self.image_loader = None   # path -> (w, h, alpha_min or None)  (bpy が使える時だけ)
        self.require_a_reader = False
        self.skip_oracle_reader = False
        self.pmx_by_name = {}
        self.known_src = set()   # .blend / 期待に出てくる元の材質名(".001" 付きの複製名を元の名前に戻すための辞書)
        self.suffixed_src = set()

    def src_of(self, m):
        """report.materials[] の source_material を「元の材質名」にそろえる(複製名 ".001" を落とす。元の名前が辞書にある時だけ)"""
        n = m.get("source_material")
        if n is None or n in self.known_src:
            return n
        b = base_name(n)
        if b != n and b in self.known_src:
            self.suffixed_src.add(n)
            return b
        return n

    # report.materials の整理
    def rmats(self):
        return self.report.get("materials", []) or []

    def file_of(self, key):
        """report の pmx_file 文字列 -> PmxFile"""
        if key in self.pmx_by_name:
            return self.pmx_by_name[key]
        b = os.path.basename(key or "")
        return self.pmx_by_name.get(b)


def resolve_pmx_path(out_dir, p):
    """report の pmx_files の1要素 -> 実ファイルのパス。出力フォルダの中に同名ファイルがあればそれを優先する
    (report には絶対パスが書かれるので、フォルダを移動・コピーしても追従できるように)"""
    inside = os.path.join(out_dir, os.path.basename(p))
    if os.path.isfile(inside):
        return inside
    if os.path.isabs(p):
        return p
    return os.path.join(out_dir, p)


# ---------------------------------------------------------------------------
# 1. 形式(ファイルごと)
# ---------------------------------------------------------------------------

def check_file_structure(C, pf):
    R = C.R
    tag = f"{pf.name}: "
    if not os.path.isfile(pf.path):
        R.add("S01.parse", "FAIL", tag + "PMX ファイルが存在しません", file=pf.name)
        return False
    ok = pf.load_raw()
    if not ok:
        R.add("S01.parse", "FAIL", tag + f"PMX として読めません: {pf.err}", file=pf.name)
        return False
    raw = pf.raw
    R.add("S01.parse", "PASS", tag + f"PMX を末尾まで読めました(頂点{raw['n_vertices']} 面{raw['n_faces']} 材質{len(raw['materials'])} "
          f"ボーン{len(raw['bones'])} モーフ{len(raw['morphs'])} テクスチャ{len(raw['textures'])})", file=pf.name)

    h = raw["header"]
    probs = []
    if abs(h["version"] - 2.0) > 1e-6:
        probs.append(f"バージョンが 2.0 ではない: {h['version']}")
    if h["encoding_flag"] != 0:
        probs.append("文字コードが UTF-16LE(0) ではない")
    if h["additional_uv"] != 0:
        probs.append(f"追加UVが 0 ではない: {h['additional_uv']}")
    R.check("S02.header", not probs, tag + "PMX 2.0 / UTF-16LE / 追加UV 0", tag + "; ".join(probs), file=pf.name)

    # インデックスサイズ
    sizes = [("vertex_index_size", raw["n_vertices"], False), ("texture_index_size", len(raw["textures"]), True),
             ("material_index_size", len(raw["materials"]), True), ("bone_index_size", len(raw["bones"]), True),
             ("morph_index_size", len(raw["morphs"]), True), ("rigid_index_size", 0, True)]
    insuff, nonmin = [], []
    for key, cnt, signed in sizes:
        sz = h[key]
        if not TL.index_size_sufficient(cnt, sz, signed):
            insuff.append(f"{key}={sz} では {cnt} 個を表せない")
        elif sz != TL.expected_index_size(cnt, signed):
            nonmin.append(f"{key}={sz}(要素数{cnt}なら{TL.expected_index_size(cnt, signed)})")
    R.check("S03.index_sizes", not insuff, tag + "インデックスサイズは足りている", tag + "; ".join(insuff), file=pf.name)
    if not insuff:
        R.check("S03.index_sizes_minimal", not nonmin, tag + "インデックスサイズは要素数から選ばれている", tag + "必要最小ではない: " + "; ".join(nonmin),
                level="WARN", file=pf.name)

    # 構造の終端
    R.check("S05.eof", raw["eof_ok"] and raw["rigid_count"] == 0 and raw["joint_count"] == 0,
            tag + "ファイル末尾まで過不足なく一致(剛体/ジョイント 0)",
            tag + f"末尾が合いません(読み終わり位置 {raw['end_pos']} / ファイルサイズ {raw['file_size']}, 剛体 {raw['rigid_count']}, ジョイント {raw['joint_count']})", file=pf.name)

    # BDEF1
    nb = len(raw["bones"])
    bi = raw["bone_idx"]
    bad = int(((bi < 0) | (bi >= max(nb, 1))).sum()) if raw["n_vertices"] else 0
    R.check("S04.bdef1", raw["weight_types"] in ([0], []) and bad == 0,
            tag + "全頂点 BDEF1 で、ボーン番号は有効", tag + f"BDEF1 以外 または 無効なボーン番号の頂点が {bad} 個(型 {raw['weight_types']})", file=pf.name)
    es = raw["edge_scale"]
    R.check("S04.edge_scale", (not len(es)) or bool(np.allclose(es, 1.0)), tag + "頂点のエッジ倍率は 1.0", tag + "エッジ倍率が 1.0 でない頂点がある", level="WARN", file=pf.name)

    # 面
    mats = raw["materials"]
    sum_idx = sum(m["index_count"] for m in mats)
    bad_mul = [m["name"] for m in mats if m["index_count"] % 3 != 0 or m["index_count"] < 0]
    probs = []
    if sum_idx != raw["n_faces"] * 3:
        probs.append(f"材質の面数の合計 {sum_idx // 3} ≠ 全体の面数 {raw['n_faces']}")
    if bad_mul:
        probs.append(f"面数が3の倍数でない材質: {bad_mul[:3]}")
    if raw["n_faces"] and raw["max_face_index"] >= raw["n_vertices"]:
        probs.append(f"面が範囲外の頂点番号を参照(最大 {raw['max_face_index']} ≥ 頂点数 {raw['n_vertices']})")
    R.check("S06.faces", not probs, tag + "面の頂点番号・材質ごとの面数は整合", tag + "; ".join(probs), file=pf.name)
    empty_mats = [m["name"] for m in mats if m["index_count"] == 0]
    R.check("S06.no_empty_material", not empty_mats, tag + "面が0の材質は無い", tag + f"面が0の材質がある: {empty_mats[:5]}", level="WARN", file=pf.name)

    # 数値
    probs = []
    for key in ("positions", "normals", "uvs"):
        a = raw[key]
        if a.size and not np.isfinite(a).all():
            probs.append(f"{key} に NaN/inf")
    if raw["normals"].size:
        ln = np.linalg.norm(raw["normals"].astype(np.float64), axis=1)
        bad_n = int((np.abs(ln - 1.0) > 0.01).sum())
        if bad_n > max(1, int(0.001 * len(ln))):
            probs.append(f"長さが 1 でない法線が {bad_n} 個")
    if raw["uvs"].size and float(np.abs(raw["uvs"]).max()) > 1e4:
        probs.append("UV の絶対値が異常に大きい")
    R.check("S07.numeric", not probs, tag + "座標・法線・UV は有限で、法線は正規化済み", tag + "; ".join(probs), file=pf.name)
    return True


def check_names_frames_textures(C, pf):
    R = C.R
    raw = pf.raw
    tag = f"{pf.name}: "
    # ボーン名
    bones = raw["bones"]
    probs = []
    if not bones:
        probs.append("ボーンが 1 本も無い")
    else:
        if bones[0]["name"] != "全ての親":
            probs.append(f"bones[0] の名前が '全ての親' ではない: {bones[0]['name']!r}")
        if bones[0]["parent"] != -1:
            probs.append("bones[0] の親が -1 ではない")
    for i, b in enumerate(bones):
        if b["parent"] != -1 and not (0 <= b["parent"] < len(bones)):
            probs.append(f"ボーン[{i}]の親番号が範囲外: {b['parent']}")
        if b["parent"] == i:
            probs.append(f"ボーン[{i}]が自分自身を親にしている")
    R.check("S08.bones_structure", not probs, tag + "ボーン0は '全ての親'、親番号は有効", tag + "; ".join(probs[:5]), file=pf.name)
    _check_names(C, "S08.bone_names", [b["name"] for b in bones], tag + "ボーン", pf)
    _check_names(C, "S09.morph_names", [m["name"] for m in raw["morphs"]], tag + "モーフ", pf)
    # 英語名(英語表示の MMD は英語名が空だと "Null_番号" とだけ出る。Windows の MMD 9.32 で確認)
    empty_e = ([b["name"] for b in bones if not b.get("name_e")] + [m["name"] for m in raw["morphs"] if not m.get("name_e")]
               + [m["name"] for m in raw["materials"] if not m.get("name_e")])
    R.check("S09.english_names", not empty_e, tag + "全ボーン・モーフ・材質に英語名がある(英語表示の MMD で Null_番号 とだけ出ない)",
            tag + f"英語名が空のボーン/モーフ/材質: {empty_e[:5]}", file=pf.name)

    # 表示枠
    disp = raw["display"]
    probs = []
    warn = []
    if len(disp) < 2:
        probs.append(f"表示枠が {len(disp)} 個しか無い(Root と 表情 が必要)")
    else:
        d0, d1 = disp[0], disp[1]
        if d0["name"] != "Root" or not d0["special"]:
            probs.append(f"表示枠[0] が special の 'Root' ではない: {d0['name']!r}/{d0['special']}")
        elif (0, 0) not in d0["items"]:
            probs.append("表示枠 'Root' にボーン0が入っていない")
        if d1["name"] != "表情" or not d1["special"]:
            probs.append(f"表示枠[1] が special の '表情' ではない: {d1['name']!r}/{d1['special']}")
        else:
            missing = [i for i in range(len(raw["morphs"])) if (1, i) not in d1["items"]]
            if missing:
                in_other = [i for i in missing if any((1, i) in d["items"] for d in disp[2:])]
                if len(in_other) == len(missing):
                    warn.append(f"モーフ {missing[:5]} は '表情' ではなく別の枠に入っている")
                else:
                    probs.append(f"'表情' 枠に入っていないモーフがある: {missing[:5]}(どの枠にも無いと MMD から操作できない)")
        for d in disp[2:]:
            if d["special"]:
                probs.append(f"表示枠 {d['name']!r} が special になっている")
        names = [d["name"] for d in disp]
        if len(set(names)) != len(names):
            probs.append("表示枠の名前が重複")
    for di, d in enumerate(disp):
        for t, idx in d["items"]:
            lim = len(bones) if t == 0 else len(raw["morphs"])
            if not (0 <= idx < lim):
                probs.append(f"表示枠[{di}] に範囲外の要素: ({t},{idx})")
    # すべてのボーンがどこかの表示枠に入っているか(入っていないと MMD の操作パネルに出ない)
    shown = {idx for d in disp for t, idx in d["items"] if t == 0}
    unseen = [i for i in range(len(bones)) if i not in shown]
    if unseen:
        probs.append(f"どの表示枠にも入っていないボーンがある: {[bones[i]['name'] for i in unseen[:5]]}")
    R.check("S10.display_frames", not probs, tag + "表示枠: Root / 表情 + パーツ枠、全ボーンとモーフが枠に入っている", tag + "; ".join(probs[:6]), file=pf.name)
    if warn:
        R.add("S10.display_frames_note", "WARN", tag + "; ".join(warn), file=pf.name)

    # テクスチャ
    tex = raw["textures"]
    probs, warns = [], []
    for i, t in enumerate(tex):
        if "/" in t:
            probs.append(f"テクスチャ[{i}] のパス区切りが '\\' ではない: {t!r}")
        if os.path.isabs(t) or re.match(r"^[A-Za-z]:", t) or t.startswith("\\") or t.startswith("/"):
            probs.append(f"テクスチャ[{i}] が絶対パス: {t!r}")
        if ".." in t.replace("\\", "/").split("/"):
            probs.append(f"テクスチャ[{i}] が親フォルダ(..)を指している: {t!r}")
        ext = os.path.splitext(t)[1].lower()
        if ext not in MMD_EXTS:
            probs.append(f"テクスチャ[{i}] の拡張子 {ext!r} は MMD で読めない: {t!r}")
        full = os.path.join(pf.dir, t.replace("\\", os.sep))
        if not os.path.isfile(full):
            probs.append(f"テクスチャ[{i}] のファイルが存在しない: {t!r}")
        elif os.path.getsize(full) == 0:
            probs.append(f"テクスチャ[{i}] のファイルが空: {t!r}")
        try:
            t.encode("ascii")
        except UnicodeEncodeError:
            warns.append(f"テクスチャ名に ASCII 以外を含む: {t!r}(日本語 Windows の MMD では読めるが、安全のため ASCII 推奨)")
    if len(set(tex)) != len(tex):
        warns.append("同じテクスチャが重複して登録されている")
    used = set()
    for m in raw["materials"]:
        for k in ("texture", "sphere"):
            if m[k] >= len(tex):
                probs.append(f"材質 {m['name']!r} の {k} 番号が範囲外: {m[k]}")
            elif m[k] >= 0:
                used.add(m[k])
        if not m["toon_shared"] and m["toon"] >= len(tex):
            probs.append(f"材質 {m['name']!r} のトゥーン番号が範囲外")
        elif not m["toon_shared"] and m["toon"] >= 0:
            used.add(m["toon"])
    unused = [tex[i] for i in range(len(tex)) if i not in used]
    if unused:
        warns.append(f"どの材質も使っていないテクスチャがある: {unused[:3]}")
    R.check("S11.textures", not probs, tag + f"テクスチャ{len(tex)}個: 相対パス・'\\'区切り・実在・MMDで読める拡張子", tag + "; ".join(probs[:6]), file=pf.name)
    if warns:
        R.add("S11.textures_note", "WARN", tag + "; ".join(warns[:4]), file=pf.name)
    # 画像として壊れていないか(読み込んで大きさがある)
    if C.image_loader is not None:
        bad = []
        for t in tex:
            full = os.path.join(pf.dir, t.replace("\\", os.sep))
            if os.path.isfile(full):
                info = C.image_loader(full)
                if info is None or info[0] <= 0 or info[1] <= 0:
                    bad.append(t)
        R.check("S11.textures_decodable", not bad, tag + "テクスチャは画像として読める", tag + f"画像として読めない: {bad[:4]}", file=pf.name)

    # 材質の値
    probs = []
    for i, m in enumerate(raw["materials"]):
        d = m["diffuse"]
        if not all(math.isfinite(x) for x in (*d, *m["specular"], *m["ambient"], m["shininess"], m["edge_size"])):
            probs.append(f"材質[{i}] に NaN/inf")
        if not (all(-1e-6 <= x <= 1.0 + 1e-6 for x in d)):
            probs.append(f"材質[{i}] {m['name']!r} の diffuse が 0〜1 の外: {d}")
        if m["shininess"] < 0 or m["edge_size"] < 0:
            probs.append(f"材質[{i}] の shininess / edge_size が負")
        if m["toon_shared"] and not (0 <= m["toon"] <= 9):
            probs.append(f"材質[{i}] の共有トゥーン番号が 0〜9 の外: {m['toon']}")
        if m["sphere_mode"] not in (0, 1, 2, 3):
            probs.append(f"材質[{i}] のスフィアモードが不正: {m['sphere_mode']}")
    R.check("S12.material_values", not probs, tag + "材質の値は範囲内", tag + "; ".join(probs[:5]), file=pf.name)
    edges = [m["name"] for m in raw["materials"] if m["edge"]]
    if not C.options.get("edge"):
        R.check("S12.edge_off", not edges, tag + "輪郭線は全材質でオフ", tag + f"輪郭線がオンの材質がある: {edges[:4]}", file=pf.name)
    names = [m["name"] for m in raw["materials"]]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        R.add("S12.material_names_unique", "WARN", tag + f"材質名が重複: {dup[:4]}(材質モーフ・VMD で混乱しやすい)", file=pf.name)
    else:
        R.add("S12.material_names_unique", "PASS", tag + "材質名は一意", file=pf.name)


def _check_names(C, rid, names, label, pf):
    R = C.R
    probs = []
    seen = {}
    for i, n in enumerate(names):
        try:
            nb = TL.cp932_len(n)
        except UnicodeEncodeError:
            probs.append(f"{label}[{i}] {n!r} は cp932 にできない文字を含む")
            continue
        if nb > 15:
            probs.append(f"{label}[{i}] {n!r} は cp932 で {nb} バイト(15 超)")
        if n == "":
            probs.append(f"{label}[{i}] の名前が空")
        if n in seen:
            probs.append(f"{label}[{i}] {n!r} が [{seen[n]}] と重複")
        seen.setdefault(n, i)
    R.check(rid, not probs, f"{label}名 {len(names)}個: 重複なし・cp932 で15バイト以内", "; ".join(probs[:6]), file=pf.name)


def check_orientation(C, pf):
    """面の向き: 材質ごとに「面法線と頂点法線の内積が正」の割合が 99% 以上"""
    R = C.R
    raw = pf.raw
    bad = []
    worst = 1.0
    for i, m in enumerate(pf.materials):
        f = pf.mat_faces(i)
        ratio, n = TL.face_orientation_ratio(raw["positions"], raw["normals"], f)
        if n and ratio < 0.99:
            bad.append(f"{m['name']}({ratio * 100:.0f}%)")
        if n:
            worst = min(worst, ratio)
    R.check("S14.face_orientation", not bad, f"{pf.name}: 全材質で面の向きが法線と一致(最悪 {worst * 100:.1f}%)",
            f"{pf.name}: 面の向きが法線と逆の材質がある: {bad[:6]}", file=pf.name)


def check_readers(C, pf):
    """独立パーサ(raw)・MMD Tools の reader(オラクル)・本体の pmx_reader が、同じ値を読むか"""
    R = C.R
    raw_c = pf.common
    mmd = None
    if C.skip_oracle_reader or TL.NO_ORACLE or pf.raw["n_vertices"] > ORACLE_READER_MAX_VERTICES:
        skipped = C.skip_oracle_reader or TL.NO_ORACLE
        why = "S2P_NO_ORACLE=1(MMD Tools のソースが無いまま回している。この項目は未実施)" if TL.NO_ORACLE else ("指定" if skipped else "頂点が" + str(ORACLE_READER_MAX_VERTICES) + "超で重すぎるため")
        R.add("S13.oracle_reader", "SKIP" if skipped else "INFO", f"{pf.name}: MMD Tools の reader は省略({why})", file=pf.name)
    else:
        try:
            mmd = TL.load_oracle(pf.path)
        except Exception as exc:  # noqa: BLE001
            R.add("S13.oracle_reader", "FAIL", f"{pf.name}: MMD Tools の reader で読めません: {type(exc).__name__}: {exc}", file=pf.name)
        if mmd is not None:
            R.add("S13.oracle_reader", "PASS", f"{pf.name}: MMD Tools の reader で読めました", file=pf.name)
            diffs = TL.compare_models(raw_c, mmd)
            R.check("S13.raw_vs_oracle", not diffs, f"{pf.name}: 独立パーサと MMD Tools の読み取り結果が一致",
                    f"{pf.name}: 独立パーサと MMD Tools の読み取りが食い違う: {diffs[:4]}", file=pf.name)
    if not TL.a_reader_available():
        R.add("S13.a_reader", "FAIL" if C.require_a_reader else "SKIP", f"{pf.name}: stage2pmx/pmx_reader.py がまだ無い", file=pf.name)
        return
    try:
        a = TL.load_a_reader(pf.path)
    except Exception as exc:  # noqa: BLE001
        R.add("S13.a_reader", "FAIL", f"{pf.name}: pmx_reader(本体)で読めません: {type(exc).__name__}: {exc}", file=pf.name)
        return
    R.add("S13.a_reader", "PASS", f"{pf.name}: pmx_reader(本体)で読めました", file=pf.name)
    other = mmd if mmd is not None else raw_c
    label = "MMD Tools" if mmd is not None else "独立パーサ"
    diffs = TL.compare_models(a, other)
    R.check("S13.a_vs_oracle", not diffs, f"{pf.name}: pmx_reader(A)と {label} の読み取り結果が一致",
            f"{pf.name}: pmx_reader(A)と {label} の読み取りが食い違う: {diffs[:4]}", file=pf.name)
    # A 自身の厳密検査(validate)も通ること(同じ作者の自己検査なので補助。主判定は上の独立パーサ/MMD Tools)
    try:
        mod = TL._import_a_reader()
        vf = getattr(mod, "validate", None)
        if callable(vf):
            problems = vf(pf.path)
            R.check("S15.a_validate", not problems, f"{pf.name}: pmx_reader.validate が問題なしと判定", f"{pf.name}: pmx_reader.validate が問題を報告: {list(problems)[:4]}", file=pf.name)
    except Exception as exc:  # noqa: BLE001
        R.add("S15.a_validate", "WARN", f"{pf.name}: pmx_reader.validate を呼べませんでした: {type(exc).__name__}: {exc}", file=pf.name)


# ---------------------------------------------------------------------------
# 2. report.json との整合
# ---------------------------------------------------------------------------

def check_report_basic(C):
    R = C.R
    rep = C.report
    probs = []
    for k, t in (("version", str), ("ok", bool), ("mode", str), ("blend", str), ("out_dir", str), ("pmx_files", list), ("elapsed_sec", (int, float)),
                 ("counts", dict), ("parts", list), ("materials", list), ("excluded", list), ("auto_fixed", list), ("warnings", list),
                 ("manual", list), ("readback", dict), ("previews", dict)):
        if k not in rep:
            probs.append(f"{k} が無い")
        elif not isinstance(rep[k], t):
            probs.append(f"{k} の型が違う({type(rep[k]).__name__})")
    R.check("R01.schema", not probs, "report.json: 必須項目が全部ある", "report.json: " + "; ".join(probs[:8]))
    if probs:
        return False
    R.check("R01.version", rep["version"] == "0.2.1", "version = 0.2.1", f"version が 0.2.1 ではない: {rep['version']!r}")
    R.check("R01.ok", rep["ok"] is True and rep["mode"] == "convert", "ok=true / mode=convert", f"ok={rep['ok']} mode={rep['mode']}")
    rb = rep["readback"]
    R.check("R01.readback", rb.get("ok") is True and not rb.get("problems"), "読み戻し検証(readback)は問題なし",
            f"readback が問題あり: ok={rb.get('ok')} problems={rb.get('problems', [])[:3]}")
    R.check("R01.elapsed", rep["elapsed_sec"] > 0, f"所要時間 {rep['elapsed_sec']:.1f} 秒", "elapsed_sec が 0 以下")
    bad_ex = [e for e in rep["excluded"] if not isinstance(e, dict) or e.get("reason") not in REASONS or not isinstance(e.get("object"), str)]
    R.check("R01.excluded_schema", not bad_ex, "excluded の形式は正しい", f"excluded の形式が不正: {bad_ex[:2]}")
    for k in ("auto_fixed", "warnings", "manual"):
        R.check(f"R01.{k}_strings", all(isinstance(x, str) for x in rep[k]), f"{k} は文字列のリスト", f"{k} に文字列以外がある")
    # pmx_files の実在
    miss = [p for p in rep["pmx_files"] if not os.path.isfile(resolve_pmx_path(C.out_dir, p))]
    R.check("R01.pmx_files_exist", rep["pmx_files"] and not miss, f"pmx_files {len(rep['pmx_files'])}個が実在", f"pmx_files が無い/実在しない: {miss[:3]}")
    # プレビュー画像(あれば実在する画像であること。作らない設定/未実装なら null)
    pv = rep.get("previews", {})
    shown = []
    for k in ("before", "after"):
        v = pv.get(k)
        if v is None:
            continue
        pth = v if os.path.isabs(v) else os.path.join(C.out_dir, v)
        info = C.image_loader(pth) if (C.image_loader is not None and os.path.isfile(pth)) else None
        ok = os.path.isfile(pth) and os.path.getsize(pth) > 0 and (C.image_loader is None or (info is not None and info[0] > 0 and info[1] > 0))
        R.check(f"R01.preview_{k}", ok, f"プレビュー画像({k})が実在し画像として読める", f"プレビュー画像({k})が無い/空/読めない: {pth}")
        shown.append(k)
    if not shown:
        R.add("R01.previews", "INFO", "プレビュー画像は無し(previews.before/after = null)")
    return True


def check_report_vs_pmx(C):
    R = C.R
    rep = C.report
    files = [f for f in C.files if f.raw is not None]
    if not files:
        return
    tot = {"vertices": sum(f.raw["n_vertices"] for f in files), "faces": sum(f.raw["n_faces"] for f in files),
           "materials": sum(len(f.raw["materials"]) for f in files), "bones": sum(len(f.raw["bones"]) for f in files),
           "morphs": sum(len(f.raw["morphs"]) for f in files)}
    counts = rep.get("counts", {})
    bad = []
    for k, v in tot.items():
        if counts.get(k) != v:
            bad.append(f"{k}: report={counts.get(k)} / PMX={v}")
    tex_total = sum(len(f.raw["textures"]) for f in files)
    tex_unique = len({(f.dir, t.lower()) for f in files for t in f.raw["textures"]})
    if counts.get("textures") not in (tex_total, tex_unique):
        bad.append(f"textures: report={counts.get('textures')} / PMX={tex_total}(重複を除くと {tex_unique})")
    R.check("R02.counts", not bad, "counts は PMX の実数と一致", "counts が PMX と食い違う: " + "; ".join(bad))

    # materials[]
    rm = C.rmats()
    probs = []
    seen = set()
    for i, m in enumerate(rm):
        pf = C.file_of(m.get("pmx_file"))
        if pf is None or pf.raw is None:
            probs.append(f"materials[{i}] の pmx_file が不明: {m.get('pmx_file')!r}")
            continue
        idx = m.get("pmx_index")
        if not isinstance(idx, int) or not (0 <= idx < len(pf.materials)):
            probs.append(f"materials[{i}] の pmx_index が範囲外: {idx}")
            continue
        key = (pf.name, idx)
        if key in seen:
            probs.append(f"materials[{i}] が同じ PMX 材質 {key} を指す(重複)")
        seen.add(key)
        pm = pf.materials[idx]
        if m.get("pmx_name") != pm["name"]:
            probs.append(f"materials[{i}] pmx_name={m.get('pmx_name')!r} ≠ PMX の名前 {pm['name']!r}")
        if m.get("face_count") != pm["face_count"]:
            probs.append(f"materials[{i}] {pm['name']!r} face_count={m.get('face_count')} ≠ PMX {pm['face_count']}")
        tx = pf.tex_name(idx)
        rt = m.get("texture")
        if rt is None and tx is not None:
            probs.append(f"{pm['name']!r}: report は texture=null だが PMX は {tx!r} を使っている")
        elif rt is not None and (tx is None or os.path.basename(tx.replace("\\", "/")).lower() != os.path.basename(str(rt).replace("\\", "/")).lower()):
            probs.append(f"{pm['name']!r}: report texture={rt!r} ≠ PMX {tx!r}")
        if m.get("baked") and rt is None:
            probs.append(f"{pm['name']!r}: baked=true なのに texture が無い")
        if m.get("kind") not in ("SIMPLE_IMAGE", "FLAT", "COMPLEX", "NONE"):
            probs.append(f"{pm['name']!r}: kind が不正: {m.get('kind')!r}")
        if m.get("alpha_mode") not in ALPHA_RANK:
            probs.append(f"{pm['name']!r}: alpha_mode が不正: {m.get('alpha_mode')!r}")
        if m.get("kind") == "NONE" and m.get("source_material") is not None:
            probs.append(f"{pm['name']!r}: kind=NONE なのに source_material がある")
    everything = {(f.name, i) for f in files for i in range(len(f.materials))}
    missing = sorted(everything - seen)
    if missing:
        probs.append(f"report.materials に載っていない PMX 材質がある: {missing[:4]}")
    R.check("R02.materials", not probs, f"report.materials {len(rm)}件は PMX と1対1で整合", "; ".join(probs[:8]))

    # alpha_mode と PMX の整合
    probs, warns = [], []
    for m in rm:
        pf = C.file_of(m.get("pmx_file"))
        if pf is None or pf.raw is None or not isinstance(m.get("pmx_index"), int) or not (0 <= m["pmx_index"] < len(pf.materials)):
            continue
        pm = pf.materials[m["pmx_index"]]
        a = pm["diffuse"][3]
        mode = m.get("alpha_mode")
        if mode == "OPAQUE" and a < 0.999:
            probs.append(f"{pm['name']!r}: OPAQUE なのに diffuse の alpha={a:.3f}")
        elif mode == "VALUE" and a >= 0.999:
            probs.append(f"{pm['name']!r}: VALUE(半透明)なのに diffuse の alpha={a:.3f}")
        elif mode == "IMAGE_ALPHA":
            tx = pf.tex_name(m["pmx_index"])
            if tx is None:
                probs.append(f"{pm['name']!r}: IMAGE_ALPHA なのにテクスチャが無い")
            elif C.image_loader is not None:
                info = C.image_loader(os.path.join(pf.dir, tx.replace("\\", os.sep)))
                if info is not None and info[2] is not None and info[2] >= 0.999:
                    warns.append(f"{pm['name']!r}: IMAGE_ALPHA だがテクスチャ {tx!r} に透明な画素が無い")
    R.check("R05.alpha_consistency", not probs, "alpha_mode は PMX の diffuse alpha / テクスチャと整合", "; ".join(probs[:6]))
    if warns:
        R.add("R05.alpha_texture", "WARN", "; ".join(warns[:4]))

    # 材質順: 不透明 → 画像の透明部分 → 半透明
    probs = []
    for pf in files:
        seq = []
        for m in rm:
            f2 = C.file_of(m.get("pmx_file"))
            if f2 is pf and isinstance(m.get("pmx_index"), int) and m.get("alpha_mode") in ALPHA_RANK:
                seq.append((m["pmx_index"], ALPHA_RANK[m["alpha_mode"]], m.get("pmx_name")))
        seq.sort()
        prev = -1
        for idx, rank, nm in seq:
            if rank < prev:
                probs.append(f"{pf.name}: 材質[{idx}] {nm!r}({[k for k, v in ALPHA_RANK.items() if v == rank][0]})が、より後ろの種類の材質の後に来ている")
                break
            prev = max(prev, rank)
    R.check("R04.material_order", not probs, "材質順は 不透明 → 画像の透明部分 → 半透明", "; ".join(probs[:4]))


def check_parts(C):
    """parts / ボーン / モーフ / 頂点の持ち主"""
    R = C.R
    rep = C.report
    parts = rep.get("parts", [])
    files = [f for f in C.files if f.raw is not None]
    opts = C.options
    if not parts:
        R.check("P00.parts_present", not opts.get("part_bones", True) and not opts.get("part_morphs", True),
                "パーツ無しの設定", "既定(パーツごとにボーン/モーフ)なのに parts が空")
        # パーツ無し: 全頂点がボーン0
        for pf in files:
            if pf.raw["n_vertices"]:
                R.check("P01.all_bone0", bool((pf.raw["bone_idx"] == 0).all()), f"{pf.name}: 全頂点がボーン0", f"{pf.name}: ボーン0でない頂点がある")
        return
    names = [p.get("name") for p in parts]
    R.check("P00.part_names_unique", len(set(names)) == len(names), f"パーツ {len(parts)} 個、名前は一意", f"パーツ名が重複: {sorted({n for n in names if names.count(n) > 1})[:4]}")
    rm = C.rmats()
    part_set = set(names)
    bad_part = [m.get("pmx_name") for m in rm if m.get("part") not in part_set]
    R.check("P00.materials_have_part", not bad_part, "全材質が既存のパーツに属している", f"パーツが不明の材質: {bad_part[:4]}")

    mats_of = defaultdict(list)
    for m in rm:
        pf = C.file_of(m.get("pmx_file"))
        if pf is not None and isinstance(m.get("pmx_index"), int):
            mats_of[m.get("part")].append((pf, m["pmx_index"]))

    # ボーン
    if opts.get("part_bones", True):
        probs, warns = [], []
        used_bones = {}
        for p in parts:
            pf = C.file_of(p.get("pmx_file"))
            bi = p.get("bone_index")
            if pf is None or pf.raw is None:
                probs.append(f"パーツ {p.get('name')!r}: pmx_file が不明")
                continue
            if not isinstance(bi, int) or not (1 <= bi < len(pf.raw["bones"])):
                probs.append(f"パーツ {p.get('name')!r}: bone_index={bi} が無効(0=全ての親は不可)")
                continue
            if (pf.name, bi) in used_bones:
                probs.append(f"パーツ {p.get('name')!r} と {used_bones[(pf.name, bi)]!r} が同じボーンを使っている")
            used_bones[(pf.name, bi)] = p.get("name")
            b = pf.raw["bones"][bi]
            if b["parent"] != 0:
                warns.append(f"パーツ {p.get('name')!r} のボーンの親が 0(全ての親)ではない: {b['parent']}")
            if not (b["movable"] and b["rotatable"] and b["operable"]):
                probs.append(f"パーツ {p.get('name')!r} のボーンが 移動/回転/操作 できない設定")
            if not b["visible"]:
                warns.append(f"パーツ {p.get('name')!r} のボーンが非表示")
        # ボーン数
        for pf in files:
            n_parts = sum(1 for p in parts if C.file_of(p.get("pmx_file")) is pf)
            if len(pf.raw["bones"]) != 1 + n_parts:
                probs.append(f"{pf.name}: ボーン数 {len(pf.raw['bones'])} ≠ 1 + パーツ数 {n_parts}")
        R.check("P01.part_bones", not probs, f"パーツごとに専用ボーン({len(parts)}本)、全て有効", "; ".join(probs[:6]))
        if warns:
            R.add("P01.part_bones_note", "WARN", "; ".join(warns[:4]))

        # ボーンの位置 = パーツの原点
        probs, skipped = [], 0
        scale = float(opts.get("scale", 12.5))
        for p in parts:
            pf = C.file_of(p.get("pmx_file"))
            bi = p.get("bone_index")
            if pf is None or pf.raw is None or not isinstance(bi, int) or not (1 <= bi < len(pf.raw["bones"])):
                continue
            org = None      # パーツ名がオブジェクト名のときだけ(コレクション単位にまとめたパーツには「原点」が無いので省略)
            for k in (p.get("name"), base_name(p.get("name") or "")):
                if k in C.origins:
                    org = C.origins[k]
                    break
            if org is None:
                skipped += 1
                continue
            expect = (org[0] * scale, org[2] * scale, org[1] * scale)
            got = pf.raw["bones"][bi]["position"]
            if not TL.near_rgb(got, expect, 0.05 + 1e-4 * scale):
                probs.append(f"パーツ {p.get('name')!r}: ボーン位置 {tuple(round(x, 3) for x in got)} ≠ 原点 {tuple(round(x, 3) for x in expect)}")
        if C.origins:
            R.check("P01.bone_position", not probs, f"ボーン位置はパーツの原点({len(parts) - skipped}件確認、{skipped}件は原点を引けず省略)", "; ".join(probs[:5]))

        # 頂点の持ち主(材質がパーツごとに分かれている時だけ。モーフ無しだと材質がパーツをまたぐので、頂点とボーンの対応は P03 で見る)
        probs = []
        owner = {}
        mats_of_iter = mats_of.items() if opts.get("part_morphs", True) else []
        for pname, lst in mats_of_iter:
            pobj = next((p for p in parts if p.get("name") == pname), None)
            if pobj is None:
                continue
            for pf, mi in lst:
                vids = pf.mat_vertex_ids(mi)
                if len(vids) == 0:
                    continue
                want = pobj.get("bone_index")
                bad = int((pf.raw["bone_idx"][vids] != want).sum())
                if bad:
                    probs.append(f"パーツ {pname!r}: 材質[{mi}] の頂点 {bad} 個がパーツのボーン({want})に付いていない")
                for v in vids[:: max(1, len(vids) // 50)]:
                    key = (pf.name, int(v))
                    if key in owner and owner[key] != pname:
                        probs.append(f"頂点 {key} が パーツ {owner[key]!r} と {pname!r} で共有されている(片方を動かすともう片方も動く)")
                        break
                    owner[key] = pname
        if opts.get("part_morphs", True):
            R.check("P02.vertex_owner", not probs, "各パーツの頂点は、そのパーツのボーンだけに BDEF1 で付いている", "; ".join(probs[:6]))
        else:
            # モーフ無し: 全頂点が「全ての親」かパーツのボーンのどれかに付いている
            valid = {(C.file_of(p.get("pmx_file")).name, p.get("bone_index")) for p in parts if C.file_of(p.get("pmx_file")) is not None and isinstance(p.get("bone_index"), int)}
            bad = 0
            for pf in files:
                ids = np.unique(pf.raw["bone_idx"]).tolist()
                bad += sum(1 for i in ids if i != 0 and (pf.name, i) not in valid)
            R.check("P02.vertex_owner", bad == 0, "全頂点が、パーツのボーン(または全ての親)に付いている", f"パーツのボーンでないボーンに付いた頂点がある({bad}種)")
    else:
        for pf in files:
            if pf.raw["n_vertices"]:
                R.check("P01.all_bone0", bool((pf.raw["bone_idx"] == 0).all()), f"{pf.name}: 全頂点がボーン0", f"{pf.name}: ボーン0でない頂点がある")

    # パーツの頂点数
    probs = []
    tot = 0
    for p in parts:
        pf = C.file_of(p.get("pmx_file"))
        if pf is None or pf.raw is None:
            continue
        n_ref = None
        if opts.get("part_morphs", True):      # 材質がパーツごとに分かれている時だけ、面が使う頂点で数えられる
            vs = set()
            for f2, mi in mats_of.get(p.get("name"), []):
                if f2 is pf:
                    vs.update(f2.mat_vertex_ids(mi).tolist())
            n_ref = len(vs)
        n_bone = int((pf.raw["bone_idx"] == p["bone_index"]).sum()) if isinstance(p.get("bone_index"), int) and opts.get("part_bones", True) else None
        vc = p.get("vertex_count")
        cands = [x for x in (n_ref, n_bone) if x is not None]
        if cands and vc not in cands:
            probs.append(f"パーツ {p.get('name')!r}: vertex_count={vc} ≠ 面が使う頂点 {n_ref}(ボーン付き {n_bone})")
        tot += vc if isinstance(vc, int) else 0
    all_v = sum(f.raw["n_vertices"] for f in files)
    if tot != all_v:
        probs.append(f"パーツの vertex_count の合計 {tot} ≠ PMX の頂点数 {all_v}")
    R.check("P03.part_vertex_counts", not probs, "パーツの頂点数は PMX と一致(合計も一致)", "; ".join(probs[:5]))

    # モーフ
    if opts.get("part_morphs", True):
        probs, warns = [], []
        used = {}
        for p in parts:
            pf = C.file_of(p.get("pmx_file"))
            mi = p.get("morph_index")
            if pf is None or pf.raw is None:
                continue
            if not isinstance(mi, int) or not (0 <= mi < len(pf.raw["morphs"])):
                probs.append(f"パーツ {p.get('name')!r}: morph_index={mi} が無効")
                continue
            if (pf.name, mi) in used:
                probs.append(f"パーツ {p.get('name')!r} と {used[(pf.name, mi)]!r} が同じモーフ")
            used[(pf.name, mi)] = p.get("name")
            mo = pf.raw["morphs"][mi]
            if mo["type"] != 8:
                probs.append(f"パーツ {p.get('name')!r}: モーフが材質モーフ(型8)ではない: 型{mo['type']}")
                continue
            if mo["panel"] != 4:
                probs.append(f"パーツ {p.get('name')!r}: モーフのパネルが「その他(4)」ではない: {mo['panel']}")
            want = {mx for f2, mx in mats_of.get(p.get("name"), []) if f2 is pf}
            got = [o["material"] for o in mo["offsets"]]
            if sorted(got) != sorted(want):
                probs.append(f"パーツ {p.get('name')!r}: モーフの対象材質 {sorted(got)[:6]} ≠ パーツの材質 {sorted(want)[:6]}")
            for o in mo["offsets"]:
                if o["operation"] != 0:
                    probs.append(f"パーツ {p.get('name')!r}: モーフが乗算(0)ではない")
                    break
                if not (abs(o["diffuse"][3]) < 1e-6):
                    probs.append(f"パーツ {p.get('name')!r}: diffuse のアルファを 0 倍していない: {o['diffuse']}")
                    break
                if not (abs(o["edge_color"][3]) < 1e-6 or abs(o["edge_size"]) < 1e-6):
                    probs.append(f"パーツ {p.get('name')!r}: エッジを 0 倍していない: color={o['edge_color']} size={o['edge_size']}")
                    break
                if not (TL.near_rgb(o["diffuse"], (1, 1, 1), 1e-6) and TL.near_rgb(o["specular"], (1, 1, 1), 1e-6) and TL.near_rgb(o["ambient"], (1, 1, 1), 1e-6)):
                    warns.append(f"パーツ {p.get('name')!r}: diffuse の RGB/specular/ambient の倍率が 1 ではない")
                    break
        if len({n for n in [p.get('name') for p in parts]}) and len(files) == 1:
            if len(files[0].raw["morphs"]) != len(parts):
                probs.append(f"モーフ数 {len(files[0].raw['morphs'])} ≠ パーツ数 {len(parts)}")
        R.check("P04.part_morphs", not probs, f"パーツごとの「非表示」材質モーフ({len(parts)}個): 対象材質が過不足なく、アルファとエッジを0倍", "; ".join(probs[:6]))
        if warns:
            R.add("P04.part_morphs_note", "WARN", "; ".join(warns[:3]))
        # 材質がパーツ単位に分かれている(同じ PMX 材質を2パーツが共有していない)
        seen = {}
        dup = []
        for p in parts:
            for pf, mi in mats_of.get(p.get("name"), []):
                key = (pf.name, mi)
                if key in seen and seen[key] != p.get("name"):
                    dup.append(key)
                seen[key] = p.get("name")
        R.check("P04.materials_not_shared", not dup, "材質はパーツごとに分かれている", f"2つのパーツが同じ PMX 材質を共有: {dup[:3]}")


# ---------------------------------------------------------------------------
# 3. 中身(.blend の正解との突き合わせ)
# ---------------------------------------------------------------------------

def _gather_source_material_info(C):
    """source_material(名前/None) -> {"tris", "bbox_min", "bbox_max", "items":[(pf, idx, rm)]}"""
    out = {}
    for m in C.rmats():
        pf = C.file_of(m.get("pmx_file"))
        if pf is None or pf.raw is None or not isinstance(m.get("pmx_index"), int) or not (0 <= m["pmx_index"] < len(pf.materials)):
            continue
        a = out.setdefault(C.src_of(m), {"tris": 0, "bbox_min": None, "bbox_max": None, "items": []})
        idx = m["pmx_index"]
        a["tris"] += pf.materials[idx]["face_count"]
        bb = pf.mat_bbox(idx)
        if bb is not None:
            a["bbox_min"] = bb[0] if a["bbox_min"] is None else np.minimum(a["bbox_min"], bb[0])
            a["bbox_max"] = bb[1] if a["bbox_max"] is None else np.maximum(a["bbox_max"], bb[1])
        a["items"].append((pf, idx, m))
    return out


def _bbox_close(lo1, hi1, lo2, hi2, tol):
    return all(abs(float(a) - float(b)) <= tol for a, b in zip(list(lo1) + list(hi1), list(lo2) + list(hi2)))


def check_geometry_vs_oracle(C):
    R = C.R
    orc = C.oracle
    if orc is None:
        R.add("G00.oracle", "SKIP", "元の .blend が無いので、幾何の突き合わせは省略")
        return
    from s2p_oracle import aggregate_by_material, aggregate_by_root, pmx_bbox
    recs = orc["records"]
    scale = float(C.options.get("scale", 12.5))
    exp_mat = aggregate_by_material(recs)
    got = _gather_source_material_info(C)

    # 三角形の総数
    exp_total = sum(a["tris"] for a in exp_mat.values())
    got_total = sum(f.raw["n_faces"] for f in C.files if f.raw is not None)
    R.check("G01.total_triangles", exp_total == got_total, f"三角形の総数が .blend の見た目と一致({got_total})",
            f".blend の見えているジオメトリは {exp_total} 三角形なのに PMX は {got_total}")

    # 材質ごと
    probs, bprobs = [], []
    for name, e in sorted(exp_mat.items(), key=lambda kv: str(kv[0])):
        g = got.get(name)
        if g is None:
            probs.append(f"{name!r}: PMX に出ていない(期待 {e['tris']} 三角形)")
            continue
        if g["tris"] != e["tris"]:
            probs.append(f"{name!r}: 三角形 {g['tris']} ≠ 期待 {e['tris']}")
        lo, hi = pmx_bbox(e["bbox_min"], e["bbox_max"], scale)
        if g["bbox_min"] is not None:
            ext = max(float(np.max(np.array(hi) - np.array(lo))), 1.0)
            tol = 0.05 + 1e-4 * ext
            if not _bbox_close(g["bbox_min"], g["bbox_max"], lo, hi, tol):
                bprobs.append(f"{name!r}: 位置の範囲が違う PMX {np.round(g['bbox_min'], 2).tolist()}..{np.round(g['bbox_max'], 2).tolist()} / 期待 {np.round(lo, 2).tolist()}..{np.round(hi, 2).tolist()}")
    extra = sorted((str(k) for k in got if k not in exp_mat))
    if extra:
        probs.append(f".blend に見えている材質に無いのに PMX に出ている: {extra[:6]}")
    R.check("G02.material_triangles", not probs, f"材質ごとの三角形数が一致({len(exp_mat)}種)", "; ".join(probs[:8]))
    R.check("G03.material_bbox", not bprobs, "材質ごとの位置(バウンディングボックス)が一致", "; ".join(bprobs[:6]))

    # パーツ
    parts = C.report.get("parts", [])
    if not parts:
        return
    roots = aggregate_by_root(recs)
    root_coll = orc.get("root_collection", {})
    pg = C.options.get("part_group", "auto")
    grouped = (pg == "collection") or (pg == "auto" and len(roots) > 100)
    part_by_name = {p["name"]: p for p in parts}
    rm = C.rmats()
    part_tris = defaultdict(lambda: defaultdict(int))
    part_items = defaultdict(list)
    part_bbox_by_bone = {}
    morph_on = C.options.get("part_morphs", True)
    bones_on = C.options.get("part_bones", True)
    part_geometry_available = True
    if morph_on:
        # 材質がパーツごとに分かれているので、材質 → パーツ で集計できる
        for m in rm:
            pf = C.file_of(m.get("pmx_file"))
            if pf is None or not isinstance(m.get("pmx_index"), int):
                continue
            part_tris[m.get("part")][C.src_of(m)] += pf.materials[m["pmx_index"]]["face_count"]
            part_items[m.get("part")].append((pf, m["pmx_index"]))
    elif bones_on:
        # モーフ無し=材質はパーツをまたいでまとまる。面の最初の頂点が付いているボーン(= パーツ)で数える
        bone_to_part = {}
        for p in parts:
            pf0 = C.file_of(p.get("pmx_file"))
            if pf0 is not None and isinstance(p.get("bone_index"), int):
                bone_to_part[(pf0.name, p["bone_index"])] = p["name"]
        for m in rm:
            pf = C.file_of(m.get("pmx_file"))
            if pf is None or not isinstance(m.get("pmx_index"), int):
                continue
            faces = pf.mat_faces(m["pmx_index"])
            if len(faces):
                ids, cnt = np.unique(pf.raw["bone_idx"][faces[:, 0]], return_counts=True)
                for bi, c in zip(ids.tolist(), cnt.tolist()):
                    part_tris[bone_to_part.get((pf.name, bi), "(全ての親)")][C.src_of(m)] += int(c)
        for p in parts:
            pf0 = C.file_of(p.get("pmx_file"))
            if pf0 is not None and isinstance(p.get("bone_index"), int):
                mask = pf0.raw["bone_idx"] == p["bone_index"]
                if mask.any():
                    pos = pf0.raw["positions"][mask]
                    part_bbox_by_bone[p["name"]] = (pos.min(axis=0).astype(float), pos.max(axis=0).astype(float))
    else:
        part_geometry_available = False      # 材質もボーンもパーツ単位でない: パーツごとの三角形/位置は PMX から読み取れない

    def part_of_root(root, owners):
        # 1) source_objects に root(または所有オブジェクト)がある 2) パーツ名が root 3) グループ化ならコレクション名
        cands = []
        for p in parts:
            so = list(p.get("source_objects") or [])
            if any(names_match(root, s) for s in so) or any(names_match(o, s) for o in owners for s in so):
                cands.append(p["name"])
        if cands:
            return cands[0]
        for p in parts:
            if names_match(p["name"], root):
                return p["name"]
        if grouped and root_coll.get(root) in part_by_name:
            return root_coll[root]
        return None

    unassigned = []
    root_to_part = {}
    for root, a in roots.items():
        pn = part_of_root(root, a["owners"])
        if pn is None:
            unassigned.append(root)
        else:
            root_to_part[root] = pn
    R.check("G04.objects_in_parts", not unassigned, f"見えているジオメトリの持ち主 {len(roots)} 組(トップの親)が全てどこかのパーツに入っている",
            f"どのパーツにも入っていない(= 消えた)オブジェクト: {unassigned[:8]}")
    # 持ち主オブジェクト(子や、インスタンスを出している側)もどこかの source_objects にいるか(緩め: WARN)
    all_so = {s for p in parts for s in (p.get("source_objects") or [])}
    unseen_owner = sorted(o for o in orc["owners"] if not any(names_match(o, s) for s in all_so) and not any(names_match(orc["owners"][o], s) for s in all_so)
                          and not any(names_match(o, p["name"]) or names_match(orc["owners"][o], p["name"]) for p in parts))
    if unseen_owner:
        R.add("G04.owners_listed", "WARN", f"report.parts[].source_objects に名前が出てこない持ち主: {unseen_owner[:6]}(グループ化パーツなら許容)")
    else:
        R.add("G04.owners_listed", "PASS", "全ての持ち主オブジェクトがパーツの source_objects か名前に出てくる")

    # パーツ単位の三角形・材質・位置
    merged = defaultdict(lambda: {"mats": defaultdict(int), "lo": None, "hi": None})
    for root, pn in root_to_part.items():
        a = roots[root]
        for mname, t in a["materials"].items():
            merged[pn]["mats"][mname] += t
        lo, hi = pmx_bbox(a["bbox_min"], a["bbox_max"], scale)
        merged[pn]["lo"] = lo if merged[pn]["lo"] is None else np.minimum(merged[pn]["lo"], lo).tolist()
        merged[pn]["hi"] = hi if merged[pn]["hi"] is None else np.maximum(merged[pn]["hi"], hi).tolist()
    probs, bprobs = [], []
    for pn, e in (merged.items() if part_geometry_available else []):
        got_m = dict(part_tris.get(pn, {}))
        if {k: v for k, v in got_m.items()} != {k: v for k, v in e["mats"].items()}:
            probs.append(f"パーツ {pn!r}: 材質別三角形 {dict(list(got_m.items())[:4])} ≠ 期待 {dict(list(e['mats'].items())[:4])}")
            continue
        items = part_items.get(pn, [])
        lo = hi = None
        if pn in part_bbox_by_bone:
            lo, hi = part_bbox_by_bone[pn]
        for pf, mi in items:
            bb = pf.mat_bbox(mi)
            if bb is None:
                continue
            lo = bb[0] if lo is None else np.minimum(lo, bb[0])
            hi = bb[1] if hi is None else np.maximum(hi, bb[1])
        if lo is not None:
            ext = max(float(np.max(np.array(e["hi"]) - np.array(e["lo"]))), 1.0)
            if not _bbox_close(lo, hi, e["lo"], e["hi"], 0.05 + 1e-4 * ext):
                bprobs.append(f"パーツ {pn!r}: 位置の範囲が違う PMX {np.round(lo, 2).tolist()}..{np.round(hi, 2).tolist()} / 期待 {np.round(e['lo'], 2).tolist()}..{np.round(e['hi'], 2).tolist()}")
    # パーツの余り(.blend に無いパーツ)
    extra_parts = [p["name"] for p in parts if p["name"] not in merged]
    if extra_parts:
        probs.append(f".blend の見えているジオメトリに対応しないパーツがある: {extra_parts[:5]}")
    if part_geometry_available:
        R.check("G05.part_triangles", not probs, f"パーツごとの材質・三角形数が一致({len(merged)}パーツ)", "; ".join(probs[:8]))
        R.check("G06.part_bbox", not bprobs, "パーツごとの位置が一致", "; ".join(bprobs[:6]))
    else:
        R.add("G05.part_triangles", "INFO", "ボーンもモーフも無い設定なので、パーツごとの三角形・位置は PMX から読み取れない(材質ごと/全体は G01〜G03 で確認済み)")
    # パーツ数
    if grouped:
        colls = {root_coll.get(r) for r in roots}      # None = シーン直下(第1階層のコレクションに入っていないもの)
        if pg == "collection":
            R.check("G07.part_grouping", len(parts) == len(colls), f"コレクション単位にまとめられている(パーツ {len(parts)} 個 = 第1階層コレクション等 {len(colls)} 個)",
                    f"コレクション単位のはずがパーツ {len(parts)} 個(コレクション等 {len(colls)} 個)", level="WARN")
        else:
            R.check("G07.part_grouping", len(parts) <= 100, f"トップの親が {len(roots)} > 100 なので、パーツは {len(parts)} 個にまとめられている(第1階層コレクション {len(colls)} 個)",
                    f"トップの親が {len(roots)} あるのにパーツが {len(parts)} 個(100 超)")
            R.check("G07.part_grouping_by_collection", len(parts) == len(colls), f"パーツ = 第1階層コレクション({len(colls)}個)",
                    f"パーツ {len(parts)} 個 ≠ 第1階層コレクション {len(colls)} 個", level="WARN")
    elif pg == "object":
        R.check("G07.part_per_root", len(parts) == len(merged) == len(roots), f"パーツ数 = トップの親の数({len(roots)})", f"パーツ数 {len(parts)} ≠ トップの親の数 {len(roots)}", level="WARN")
    else:
        R.check("G07.part_per_root", len(parts) == len(merged) == len(roots), f"パーツ数 = トップの親の数({len(roots)})",
                f"パーツ数 {len(parts)} ≠ トップの親の数 {len(roots)}", level="WARN")


def check_excluded(C, hidden_spec, not_geometry, must_not_materials, include_hidden=False):
    """hidden_spec: {name: {"reasons": [...], "level": "must"|"should"}}"""
    R = C.R
    ex = {e["object"]: e["reason"] for e in C.report.get("excluded", []) if isinstance(e, dict) and "object" in e}
    if include_hidden:
        R.add("X01.excluded", "SKIP", "--include-hidden の実行では「隠したものを除外する」判定は行わない")
    else:
        must_bad, should_bad = [], []
        for name, spec in hidden_spec.items():
            reasons = spec["reasons"]
            lvl = spec.get("level", "must")
            hit = None
            for k, v in ex.items():
                if names_match(k, name):
                    hit = v
                    break
            if hit is None:
                (must_bad if lvl == "must" else should_bad).append(f"{name}: excluded に載っていない")
            elif hit not in reasons:
                (must_bad if lvl == "must" else should_bad).append(f"{name}: 理由 {hit!r} ≠ 期待 {reasons}")
        R.check("X01.excluded_must", not must_bad, "隠した下書きは excluded に正しい理由で載っている", "; ".join(must_bad[:8]))
        if should_bad:
            R.add("X01.excluded_should", "WARN", "複製元など(隠れているが複製経由で見える物): " + "; ".join(should_bad[:6]))
        else:
            R.add("X01.excluded_should", "PASS", "複製元などの隠れたオブジェクトも excluded に載っている")
        # 隠したオブジェクトがパーツに入っていない
        must_names = [n for n, s in hidden_spec.items() if s.get("level", "must") == "must"]
        so = {s for p in C.report.get("parts", []) for s in (p.get("source_objects") or [])} | {p.get("name") for p in C.report.get("parts", [])}
        leaked = [n for n in must_names if any(names_match(n, s) for s in so)]
        R.check("X02.hidden_not_in_parts", not leaked, "隠した下書きはどのパーツにも入っていない", f"隠したはずのオブジェクトがパーツに入っている: {leaked[:6]}")
    # ライト/カメラ
    ng_bad = [n for n in not_geometry if not any(names_match(e, n) and r == "not_geometry" for e, r in ex.items())]
    if not_geometry:
        R.check("X03.not_geometry", not ng_bad, "ライト・カメラは「PMXに入らない」として excluded に載っている",
                f"excluded(not_geometry)に載っていないライト/カメラ: {ng_bad[:6]}", level="WARN")
    # 出てはいけない材質
    if not include_hidden and must_not_materials:
        srcs = {C.src_of(m) for m in C.rmats()}
        names = {m.get("pmx_name") for m in C.rmats()}
        leaked = [n for n in must_not_materials if n in srcs or any(n in (x or "") for x in names)]
        R.check("X04.no_draft_materials", not leaked, "下書き専用の材質は PMX に出ていない", f"下書き専用の材質が出ている: {leaked[:6]}")


# ---------------------------------------------------------------------------
# 材質の意図(expected_v2.json / manifest 共通)
# ---------------------------------------------------------------------------

def _uv_range(pf, idxs):
    ids = np.unique(np.concatenate([pf.mat_vertex_ids(i) for i in idxs])) if idxs else np.array([], dtype=np.int64)
    if len(ids) == 0:
        return None
    uv = pf.raw["uvs"][ids]
    return [float(uv[:, 0].min()), float(uv[:, 0].max())], [float(uv[:, 1].min()), float(uv[:, 1].max())]


def evaluate_intent(C, src, intent, items):
    """items: [(pf, idx, report_material)] ← source_material == src の PMX 材質たち。
    戻り値: [(aspect, status, message)]"""
    out = []
    soft_kind = bool(intent.get("soft_kind"))

    def add(aspect, ok, msg_ok, msg_ng, level="FAIL"):
        out.append((aspect, "PASS" if ok else level, msg_ok if ok else msg_ng))

    if not items:
        return [("exported", "FAIL", f"{src!r} が PMX に出ていない")]
    out.append(("exported", "PASS", "PMX に出ている"))
    rms = [it[2] for it in items]
    pms = [it[0].materials[it[1]] for it in items]
    # 「ベイクしない」設定: 画像1枚にならない材質は単色になる(画像は付かず、baked=false)。その旨がレポートに出ていること
    if not C.options.get("bake", True) and (intent.get("baked") or intent.get("kind") == "COMPLEX"):
        texs0 = [it[0].tex_name(it[1]) for it in items]
        add("not_baked", all(not m.get("baked") for m in rms) and all(t is None for t in texs0), "ベイクしない設定どおり単色(画像なし・baked=false)", f"ベイクしない設定なのにベイク画像が付いている: {texs0[:2]}")
        txt = "\n".join(C.report.get("warnings", []) + C.report.get("manual", []) + C.report.get("auto_fixed", []))
        add("not_baked_reported", src in txt, "単色になったことがレポートに出ている", f"ベイクしないで単色にした材質 {src!r} がレポート(warnings/manual)に出ていない", "WARN")
        return out

    kinds = {m.get("kind") for m in rms}
    if intent.get("kind"):
        add("kind", kinds == {intent["kind"]}, f"kind={intent['kind']}", f"kind={sorted(kinds)} ≠ 期待 {intent['kind']}", "WARN" if soft_kind else "FAIL")
    if intent.get("kind_any_of"):
        add("kind", kinds <= set(intent["kind_any_of"]), f"kind ∈ {intent['kind_any_of']}", f"kind={sorted(kinds)} ∉ {intent['kind_any_of']}", "WARN" if soft_kind else "FAIL")

    texs = [it[0].tex_name(it[1]) for it in items]
    if "texture" in intent:
        want = intent["texture"]
        if want is None:
            add("texture", all(t is None for t in texs) and not any(m.get("baked") for m in rms), "テクスチャ無し(単色)", f"テクスチャ無しのはずが {texs[:2]}")
        else:
            okt = all(t is not None and os.path.basename(t.replace("\\", "/")).lower() == want.lower() for t in texs)
            alt = bool(intent.get("alt_texture_baked")) and all(t is not None and m.get("baked") for t, m in zip(texs, rms))
            add("texture", okt or alt, f"テクスチャ {want}" + ("(ベイクで代替)" if (alt and not okt) else ""), f"テクスチャ {texs[:2]} ≠ 期待 {want}")
    if intent.get("texture_must_not_be"):
        bad = [t for t in texs if t and os.path.basename(t.replace("\\", "/")).lower() in {x.lower() for x in intent["texture_must_not_be"]}]
        add("texture_not", not bad, "誤った画像(法線/粗さ等)を使っていない", f"使ってはいけない画像を使っている: {bad[:2]}")
    if intent.get("must_texture"):
        add("must_texture", all(t is not None for t in texs), "画像かベイク画像が付いている", "テクスチャが付いていない(単色に落ちている)", "WARN" if soft_kind else "FAIL")
    if "baked" in intent and intent["baked"] is not None:
        add("baked", all(bool(m.get("baked")) == bool(intent["baked"]) for m in rms), f"baked={intent['baked']}",
            f"baked={[m.get('baked') for m in rms][:3]} ≠ 期待 {intent['baked']}")
    if intent.get("flat_color") is not None:
        fc = intent["flat_color"]
        good = []
        for pm, t in zip(pms, texs):
            raw_ok = TL.near_rgb(pm["diffuse"], fc, 0.03)
            srgb_ok = TL.near_rgb(pm["diffuse"], [TL.srgb_encode(x) for x in fc], 0.03)
            if C.options.get("flat_srgb", True):
                good.append(t is None and srgb_ok)          # 既定(単色は sRGB に直して書く)なら、sRGB に直した色であること
            else:
                good.append(t is None and raw_ok)           # --flat-linear なら Blender の数値のまま
        lvl = "WARN" if (soft_kind or intent.get("soft")) else "FAIL"
        add("flat_color", all(good), f"単色 {tuple(round(x, 2) for x in fc)}(diffuse に反映)", f"単色が違う: diffuse={[tuple(round(x, 2) for x in p['diffuse']) for p in pms[:2]]} 期待 {fc}", lvl)
    if intent.get("alpha_mode"):
        modes = {m.get("alpha_mode") for m in rms}
        add("alpha_mode", modes == {intent["alpha_mode"]}, f"alpha_mode={intent['alpha_mode']}", f"alpha_mode={sorted(modes)} ≠ 期待 {intent['alpha_mode']}", "WARN" if intent.get("soft_alpha") else "FAIL")
    if intent.get("alpha_value") is not None:
        add("alpha_value", all(abs(pm["diffuse"][3] - intent["alpha_value"]) <= 0.03 for pm in pms), f"alpha≈{intent['alpha_value']}",
            f"alpha={[round(pm['diffuse'][3], 3) for pm in pms[:3]]} ≠ 期待 {intent['alpha_value']}", "WARN" if intent.get("soft_alpha") else "FAIL")
    if "double_sided" in intent and intent["double_sided"] is not None:
        add("double_sided", all(pm["double_sided"] == bool(intent["double_sided"]) for pm in pms), f"両面表示={intent['double_sided']}",
            f"両面表示={[pm['double_sided'] for pm in pms[:3]]} ≠ 期待 {intent['double_sided']}")
    if "edge" in intent:
        add("edge", all(pm["edge"] == bool(intent["edge"]) for pm in pms), f"輪郭線={intent['edge']}", f"輪郭線={[pm['edge'] for pm in pms[:3]]} ≠ 期待 {intent['edge']}")
    if intent.get("distinct_from"):
        mine = {t for t in texs if t}
        other = getattr(C, "_tex_by_src", {}).get(intent["distinct_from"], set())
        add("distinct_from", bool(mine) and not (mine & other), f"{intent['distinct_from']} とは別のファイルとして出力されている(同名の別画像が上書きし合っていない)",
            f"{intent['distinct_from']} と同じテクスチャ {sorted(mine & other)[:2]} を指している(同じファイル名の別画像が上書きされた疑い)")
    if intent.get("convert_to_png"):
        add("convert_to_png", all(t is not None and t.lower().endswith(".png") for t in texs), "MMDで読める PNG に変換されている", f"PNG になっていない: {texs[:2]}")
    if intent.get("search_found"):
        add("search_found", all(t is not None for t in texs), "別の場所にあった画像を自動で見つけた", "画像を見つけられず単色になっている")
    # 画像の中身(大きさ・平均色・ばらつき)
    if C.image_loader is not None and (intent.get("image_size") or intent.get("image_mean") or intent.get("image_nonflat")):
        infos = []
        for (pf, idx, _), t, m in zip(items, texs, rms):
            infos.append((m, t, C.image_loader(os.path.join(pf.dir, t.replace("\\", os.sep))) if t else None))
        if intent.get("image_size"):
            bad = [t for m, t, i in infos if t and not m.get("baked") and (i is None or [i[0], i[1]] != list(intent["image_size"]))]
            lvl = "WARN" if soft_kind else "FAIL"
            add("image_size", not bad, f"画像の大きさが元と同じ {intent['image_size']}", f"画像の大きさが元と違う/読めない: {bad[:2]}(元 {intent['image_size']})", lvl)
        if intent.get("image_mean"):
            tol = float(intent.get("image_mean_tol", 0.03))
            bad = [f"{t}: 平均 {np.round(i[3], 2).tolist()}" for m, t, i in infos if t and not m.get("baked") and i is not None and i[3] is not None
                   and not all(abs(a - b) <= tol for a, b in zip(i[3], intent["image_mean"]))]
            add("image_mean", not bad, f"画像の中身(平均色)が元と一致 {np.round(intent['image_mean'], 2).tolist()}", f"画像の中身が元と違う(色が変わった/真っ黒/空など): {bad[:2]}(元 {np.round(intent['image_mean'], 2).tolist()})",
                "WARN" if soft_kind else "FAIL")
        if intent.get("image_nonflat"):
            bad = [t for m, t, i in infos if t and (i is None or i[4] is None or i[4] < 0.005)]
            add("image_nonflat", not bad, "ベイクした画像は一色ではない(模様がある)", f"ベイクした画像が一色/空: {bad[:2]}")
    # ベイクした画像の大きさ = ベイクの解像度(既定 1024)。大きいオブジェクトは自動で 2 倍ずつ大きくなる(上限 4096。bake_detail_cm=0 なら常に設定値)
    if C.image_loader is not None and any(m.get("baked") for m in rms):
        want = int(C.options.get("bake_size", 1024))
        detail = float(C.options.get("bake_detail_cm", 1.0) or 0.0)
        def _size_ok(w, h):
            if w != h or w > 4096:
                return False
            if detail <= 0:
                return w == want
            s = want
            while s < w and s < 4096:
                s *= 2
            return w == s
        bad = []
        for (pf, idx, _), t, m in zip(items, texs, rms):
            if t and m.get("baked"):
                i = C.image_loader(os.path.join(pf.dir, t.replace("\\", os.sep)))
                if i is None or not _size_ok(i[0], i[1]):
                    bad.append(f"{t}: {None if i is None else (i[0], i[1])}")
        rule = f"{want}x{want}" + ("(大きい物は 2 倍ずつ、上限 4096)" if detail > 0 else "(自動調整なし)")
        add("baked_size", not bad, f"ベイク画像は {rule}", f"ベイク画像の大きさが {rule} でない: {bad[:2]}")
    # 灰色の代用
    gray = [pm for pm, t in zip(pms, texs) if t is None and TL.near_rgb(pm["diffuse"], GRAY, 0.01)]
    if gray and not intent.get("grey_ok"):
        out.append(("not_gray", "FAIL", "灰色(0.8)の代用になっている(意図したケースではない)"))
    else:
        out.append(("not_gray", "PASS", "灰色の代用ではない" if not gray else "灰色の代用(意図したケース)"))
    # UV
    uvr = intent.get("uv_u_range") or intent.get("uv_v_range")
    if uvr:
        by_file = defaultdict(list)
        for pf, idx, _ in items:
            by_file[pf].append(idx)
        us, vs = [], []
        for pf, idxs in by_file.items():
            r = _uv_range(pf, idxs)
            if r:
                us.append(r[0])
                vs.append(r[1])
        if us:
            u = [min(x[0] for x in us), max(x[1] for x in us)]
            v = [min(x[0] for x in vs), max(x[1] for x in vs)]
            ok = True
            if intent.get("uv_u_range"):
                ok &= abs(u[0] - intent["uv_u_range"][0]) <= 0.02 and abs(u[1] - intent["uv_u_range"][1]) <= 0.02
            if intent.get("uv_v_range"):
                ok &= abs(v[0] - intent["uv_v_range"][0]) <= 0.02 and abs(v[1] - intent["uv_v_range"][1]) <= 0.02
            alt = False
            if not ok and intent.get("tile_alt_baked_uv") and all(m.get("baked") for m in rms):
                a0, a1 = intent["tile_alt_baked_uv"]
                alt = abs(u[0] - a0) <= 0.02 and abs(u[1] - a1) <= 0.02
            add("uv_range", ok or alt, f"UV の範囲 U={np.round(u, 2).tolist()} V={np.round(v, 2).tolist()}" + ("(ベイクで代替)" if alt and not ok else ""),
                f"UV の範囲が違う: U={np.round(u, 2).tolist()} V={np.round(v, 2).tolist()} 期待 U={intent.get('uv_u_range')} V={intent.get('uv_v_range')}")
    return out


def check_intents(C, intents, per_aspect=False, prefix="M"):
    """intents: {source_material: intent}"""
    R = C.R
    by_src = defaultdict(list)
    for m in C.rmats():
        pf = C.file_of(m.get("pmx_file"))
        if pf is None or pf.raw is None or not isinstance(m.get("pmx_index"), int) or not (0 <= m["pmx_index"] < len(pf.materials)):
            continue
        by_src[C.src_of(m)].append((pf, m["pmx_index"], m))
    C._tex_by_src = {src: {it[0].tex_name(it[1]) for it in lst if it[0].tex_name(it[1])} for src, lst in by_src.items()}
    for src, intent in intents.items():
        res = evaluate_intent(C, src, intent, by_src.get(src, []))
        if per_aspect:
            for aspect, st, msg in res:
                R.add(f"{prefix}.{src}.{aspect}", st, msg)
        else:
            st = "FAIL" if any(s == "FAIL" for _, s, _ in res) else ("WARN" if any(s == "WARN" for _, s, _ in res) else "PASS")
            msgs = [f"{a}: {m}" for a, s, m in res if s != "PASS"]
            R.add(f"{prefix}.{src}", st, ("; ".join(msgs) if msgs else f"{len(res)}項目すべて期待どおり"), aspects=[a for a, _, _ in res])


def check_gray_substitutes(C, allowed):
    """どの意図にも書かれていない材質で、テクスチャ無し + diffuse=0.8 灰色 があれば失敗"""
    R = C.R
    bad = []
    for m in C.rmats():
        pf = C.file_of(m.get("pmx_file"))
        if pf is None or pf.raw is None or not isinstance(m.get("pmx_index"), int) or not (0 <= m["pmx_index"] < len(pf.materials)):
            continue
        pm = pf.materials[m["pmx_index"]]
        if m.get("kind") == "NONE" or m.get("source_material") is None:
            continue      # 材質が割り当てられていない面の既定色は「意図した代用」
        if not C.options.get("bake", True) and m.get("kind") == "COMPLEX":
            continue      # ベイクしない設定で単色にした材質(レポートに出ていることは材質ごとの判定で見る)
        if pf.tex_name(m["pmx_index"]) is None and TL.near_rgb(pm["diffuse"], GRAY, 0.01) and C.src_of(m) not in allowed:
            bad.append(f"{pm['name']}(元の材質 {m.get('source_material')!r}, kind={m.get('kind')})")
    R.check("X05.no_gray_substitute", not bad, "灰色(0.8)の代用は、意図したケース以外に無い", f"意図していない灰色の代用: {bad[:8]}")


def check_manual_list(C, expect_manual_names, case_names=None):
    R = C.R
    man = C.report.get("manual", [])
    text = "\n".join(man)
    miss = [n for n in expect_manual_names if n not in text]
    R.check("X06.manual_expected", not miss, "直せなかったもの(画像が見つからない等)が「手作業が必要」に載っている", f"「手作業が必要」に載っていない: {miss[:6]}")
    # 想定外の名前が載っていないか(緩め)
    if C.manifest is not None:
        known = set(C.manifest.get("materials", {}).keys())
        unexpected = [m for m in known if m in text and m not in expect_manual_names]
        if unexpected:
            R.add("X06.manual_unexpected", "WARN", f"想定していない材質が「手作業が必要」に載っている: {unexpected[:5]}")
        else:
            R.add("X06.manual_unexpected", "PASS", "「手作業が必要」に余計な材質は載っていない")


def check_must_report(C, spec, cid, requires_bake=False):
    """spec: {"manual": [...部分文字列...], "auto_fixed": [...], "warnings": [...]}。manual は必須(FAIL)、その他は WARN。
    requires_bake=True の項目は、ベイクしない設定のときは「ベイクした」と書かれないので確認しない"""
    R = C.R
    for key, items in (spec or {}).items():
        if requires_bake and key == "auto_fixed" and not C.options.get("bake", True):
            continue
        lines = C.report.get(key, [])
        text = "\n".join(lines)
        for sub in items:
            ok = sub in text
            level = "FAIL" if key == "manual" else "WARN"
            R.add(f"{cid}/report.{key}", "PASS" if ok else level, f"report.{key} に {sub!r} の記載あり" if ok else f"report.{key} に {sub!r} の記載が無い")


# ---------------------------------------------------------------------------
# シーン別の判定
# ---------------------------------------------------------------------------

def run_scene_test_stage(C):
    exp = C.expected
    R = C.R
    cases = exp.get("cases", {})
    inc = bool(C.options.get("include_hidden"))
    extra = exp.get("include_hidden", {}) if inc else {}
    # パーツ
    exp_parts = list(exp.get("parts") or [])
    if inc:
        exp_parts += list(extra.get("parts_extra", []))
    if exp_parts and C.options.get("part_group", "auto") != "collection":
        got = [p["name"] for p in C.report.get("parts", [])]
        miss = [n for n in exp_parts if not any(names_match(n, g) for g in got)]
        xtra = [g for g in got if not any(names_match(n, g) for n in exp_parts)]
        R.check("T00.parts_set", not miss and not xtra, f"パーツは期待の {len(exp_parts)} 個と一致", f"パーツが違う: 足りない={miss[:5]} 余計={xtra[:5]}")
    # 隠したもの・ライト/カメラ・出てはいけない材質(ケースの記述を集める)
    hidden, not_geo, must_not = {}, [], []
    for case in cases.values():
        hidden.update(case.get("excluded") or {})
        not_geo += case.get("not_geometry") or []
        must_not += case.get("must_not_materials") or []
    check_excluded(C, hidden, not_geo, must_not, include_hidden=inc)
    # 材質の意図
    intents = {}
    for cid, case in cases.items():
        for src, it in (case.get("materials") or {}).items():
            intents[src] = it
    if inc:
        intents.update(extra.get("materials", {}))
    check_intents(C, intents, per_aspect=True, prefix="T")
    allowed_gray = {s for s, it in intents.items() if it.get("grey_ok")}
    check_gray_substitutes(C, allowed_gray)
    # ケースごとの追加
    expect_manual = []
    infos = _gather_source_material_info(C)
    for cid, case in cases.items():
        spec = case.get("must_report") or {}
        if spec:
            check_must_report(C, spec, cid, requires_bake=bool(case.get("requires_bake")))
        expect_manual += spec.get("manual", [])
        for src, g in (case.get("geometry") or {}).items():
            got = infos.get(src)
            if got is None or got["bbox_min"] is None:
                R.add(f"{cid}/bbox_fixed", "FAIL", f"{src!r} が PMX に無いので位置を比べられない")
                continue
            k = float(C.options.get("scale", 12.5)) / 12.5
            tol = g.get("tolerance", 0.05) * max(1.0, k)
            lo = [x * k for x in g["bbox_pmx"]["min"]]
            hi = [x * k for x in g["bbox_pmx"]["max"]]
            ok = _bbox_close(got["bbox_min"], got["bbox_max"], lo, hi, tol)
            R.add(f"{cid}/bbox_fixed", "PASS" if ok else "FAIL",
                  "位置が固定の期待値(MMD Tools 解析由来)と一致" if ok else f"位置が違う: PMX {np.round(got['bbox_min'], 2).tolist()}..{np.round(got['bbox_max'], 2).tolist()} / 期待 {lo}..{hi}")
        if case.get("part") and C.options.get("part_group", "auto") != "collection":
            pn = case["part"]
            p = next((p for p in C.report.get("parts", []) if names_match(pn, p["name"])), None)
            R.add(f"{cid}/part", "PASS" if p else "FAIL", f"パーツ {pn!r} がある" if p else f"パーツ {pn!r} が無い")
            if p is not None:
                if case.get("bone"):
                    want_b = C.options.get("part_bones", True)
                    okb = (isinstance(p.get("bone_index"), int) and p["bone_index"] >= 1) if want_b else (p.get("bone_index") in (None, 0))
                    R.add(f"{cid}/bone", "PASS" if okb else "FAIL",
                          ("パーツごとのボーンがある" if want_b else "ボーン無しの設定どおり") if okb else f"ボーンの有無が設定と合わない: bone_index={p.get('bone_index')}")
                if case.get("morph"):
                    want_m = C.options.get("part_morphs", True)
                    okm = (isinstance(p.get("morph_index"), int) and p["morph_index"] >= 0) if want_m else (p.get("morph_index") is None)
                    R.add(f"{cid}/morph", "PASS" if okm else "FAIL",
                          ("パーツごとの「非表示」モーフがある" if want_m else "モーフ無しの設定どおり") if okm else f"モーフの有無が設定と合わない: morph_index={p.get('morph_index')}")
            for s_ in case.get("source_objects_in_part") or []:
                ok = p is not None and (any(names_match(s_, x) for x in (p.get("source_objects") or [])) or names_match(s_, p["name"]))
                R.add(f"{cid}/part_source", "PASS" if ok else "FAIL", f"{s_!r} がパーツ {pn!r} に入っている" if ok else f"{s_!r} がパーツ {pn!r} の source_objects に無い")
            # このパーツが持つ材質は、期待した材質だけ(余計な材質が混ざっていない)
            want = set((case.get("materials") or {}).keys())
            if p is not None and want:
                have = {C.src_of(m) for m in C.rmats() if m.get("part") == p["name"]}
                R.add(f"{cid}/part_materials", "PASS" if have == want else "FAIL", f"パーツの材質 {sorted(map(str, have))} が期待どおり" if have == want else f"パーツの材質 {sorted(map(str, have))} ≠ 期待 {sorted(want)}")
    check_manual_list(C, expect_manual)
    for name, spec in (exp.get("cross") or {}).items():
        src = spec["source_material"]
        items = [m for m in C.rmats() if C.src_of(m) == src]
        tris = sum(C.file_of(m["pmx_file"]).materials[m["pmx_index"]]["face_count"] for m in items if C.file_of(m.get("pmx_file")) is not None)
        parts_of = sorted({str(m.get("part")) for m in items})
        morph_on = C.options.get("part_morphs", True)
        grouped = C.options.get("part_group", "auto") == "collection"
        need_parts = spec.get("min_parts", 1) if (morph_on and not grouped) else 1
        ok = tris == spec["tris"] and len(parts_of) >= need_parts
        R.add(f"cross/{name}", "PASS" if ok else "FAIL", f"材質 {src!r}: 三角形 {tris}、パーツ {parts_of}" if ok else f"材質 {src!r}: 三角形 {tris}(期待 {spec['tris']})、パーツ {parts_of}(期待 {need_parts} 個以上)")
        if not morph_on or grouped:
            # モーフが無い(または同じパーツにまとまる)ときは、同じ元の材質が1つの PMX 材質にまとまっているはず
            R.add(f"cross/{name}_merged", "PASS" if len(items) == 1 else "FAIL",
                  f"材質 {src!r} は 1 つの PMX 材質にまとまっている" if len(items) == 1 else f"材質 {src!r} が {len(items)} 個の PMX 材質に分かれたまま(モーフ無し/同一パーツなのでまとまるはず)")


def run_scene_realistic(C):
    R = C.R
    man = C.manifest or {}
    check_excluded(C, man.get("hidden", {}), man.get("not_geometry", []), man.get("must_not_materials", []), include_hidden=C.options.get("include_hidden", False))
    intents = man.get("materials", {})
    check_intents(C, intents, per_aspect=False, prefix="M")
    allowed_gray = {s for s, it in intents.items() if it.get("grey_ok")}
    check_gray_substitutes(C, allowed_gray)
    check_manual_list(C, man.get("expect_manual", []))
    # 名前の扱い(長い・日本語・不正文字)はボーン/モーフ名の検査(S08/S09)で一括判定済み。ここでは「出力に反映されたか」だけ見る
    parts = C.report.get("parts", [])
    names = man.get("names", {})
    for key, objs in names.items():
        pn = [p for p in parts if any(names_match(o, p["name"]) or any(names_match(o, s) for s in (p.get("source_objects") or [])) for o in objs)]
        R.check(f"N.{key}", len(pn) >= 1, f"{key}: 対象オブジェクトがパーツとして出力されている({len(pn)}パーツ)", f"{key}: 対象オブジェクトがどのパーツにも無い")
        if key == "long_same_prefix":
            bones_by_part = {}
            for p in pn:
                pf = C.file_of(p.get("pmx_file"))
                if pf and isinstance(p.get("bone_index"), int) and 0 <= p["bone_index"] < len(pf.raw["bones"]):
                    bones_by_part[p["name"]] = pf.raw["bones"][p["bone_index"]]["name"]
            R.check("N.long_same_prefix_unique", len(set(bones_by_part.values())) == len(bones_by_part) and len(bones_by_part) == len(objs),
                    f"同じ書き出しの長い名前 {len(objs)} 個が、切り詰め後も別々のボーン名になっている", f"切り詰めでボーン名が衝突/欠落: {bones_by_part}")
    # 規模(情報)
    nv = sum(f.raw["n_vertices"] for f in C.files if f.raw is not None)
    R.add("Z00.scale_info", "INFO", f"出力 PMX: 頂点 {nv} / 面 {sum(f.raw['n_faces'] for f in C.files if f.raw is not None)} / 材質 {sum(len(f.raw['materials']) for f in C.files if f.raw is not None)}")


def run_scene_big(C):
    R = C.R
    nv = sum(f.raw["n_vertices"] for f in C.files if f.raw is not None)
    R.add("B00.size", "INFO", f"出力 PMX の頂点数 {nv}")
    warns = C.report.get("warnings", [])
    text = "\n".join(warns)
    big = nv > 500_000
    if C.options.get("split"):
        R.check("B01.split", len(C.files) > 1, f"分割して {len(C.files)} 個の PMX が出ている", "--split を指定したのに PMX が1個のまま")
        for f in C.files:
            if f.raw is not None:
                R.check("B01.split_size", f.raw["n_vertices"] <= 500_000, f"{f.name}: 頂点 {f.raw['n_vertices']} ≤ 50万", f"{f.name}: 分割後も頂点が 50万 超: {f.raw['n_vertices']}", level="WARN")
    else:
        # 頂点が 10万超で注意、50万超で警告をレポートに出す
        if nv > 100_000:
            kw = "警告" if big else "注意"
            R.check("B02.vertex_warning", kw in text or ("頂点" in text and ("万" in text or str(nv)[:3] in text)),
                    f"頂点 {nv} に対する {kw} が warnings にある", f"頂点 {nv} なのに「{kw}」を出していない(warnings: {warns[:2]})")


# ---------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------

def make_image_loader():
    """path -> (幅, 高さ, アルファの最小値|None, 平均RGB|None, RGBのばらつき|None)。読めなければ None。bpy が使える時だけ"""
    try:
        import bpy
    except ImportError:
        return None
    cache = {}

    def loader(path):
        if path in cache:
            return cache[path]
        info = None
        try:
            img = bpy.data.images.load(path, check_existing=False)
            w, h = img.size[0], img.size[1]
            amin = mean = std = None
            ch = img.channels
            if w > 0 and h > 0 and ch >= 3 and w * h <= 4096 * 4096:
                n = w * h * ch
                if n <= 80_000_000:
                    buf = np.empty(n, dtype=np.float32)
                    img.pixels.foreach_get(buf)
                    px = buf.reshape(-1, ch)
                    if ch >= 4:
                        amin = float(px[:, 3].min())
                    mean = px[:, :3].mean(axis=0).tolist()
                    std = float(px[:, :3].std(axis=0).mean())
            info = (w, h, amin, mean, std)
            bpy.data.images.remove(img)
        except Exception:  # noqa: BLE001
            info = None
        cache[path] = info
        return info

    return loader


def _safe(C, stage, fn, *a):
    """判定の途中で想定外の壊れ方をしても、判定全体が落ちないようにする(落ちたこと自体を FAIL として残す)"""
    try:
        return fn(*a)
    except Exception as exc:  # noqa: BLE001
        import traceback
        C.R.add(f"Z99.exception.{stage}", "FAIL", f"判定の途中で例外({stage}): {type(exc).__name__}: {exc}", trace=traceback.format_exc()[-600:])
        return None


def run_all(C):
    R = C.R
    if not _safe(C, "report_basic", check_report_basic, C):
        return C.R
    C.pmx_by_name = {}
    for p in C.report["pmx_files"]:
        pf = PmxFile(resolve_pmx_path(C.out_dir, p))
        C.files.append(pf)
        C.pmx_by_name[p] = pf
        C.pmx_by_name[pf.name] = pf
    for pf in C.files:
        if _safe(C, "structure", check_file_structure, C, pf):
            _safe(C, "names", check_names_frames_textures, C, pf)
            if _faces_ok(pf):
                _safe(C, "orientation", check_orientation, C, pf)
            _safe(C, "readers", check_readers, C, pf)
    if any(f.raw is None or not _faces_ok(f) for f in C.files):
        R.add("Z00.abort", "INFO", "PMX の構造が壊れているので、以降の判定(report/幾何/パーツ)は省略")
        return R
    _fill_known_src(C)
    _safe(C, "output_layout", check_output_layout, C)
    _safe(C, "report_vs_pmx", check_report_vs_pmx, C)
    _safe(C, "parts", check_parts, C)
    _safe(C, "geometry", check_geometry_vs_oracle, C)
    if C.scene == "test_stage" and C.expected:
        _safe(C, "scene", run_scene_test_stage, C)
    elif C.scene == "realistic":
        _safe(C, "scene", run_scene_realistic, C)
    elif C.scene == "big":
        _safe(C, "scene", run_scene_big, C)
    if C.suffixed_src:
        R.add("R02.source_material_suffix", "WARN", f"report.materials[].source_material に複製名(.001 付き)が出ている: {sorted(C.suffixed_src)[:4]}(元の材質名で報告するのが望ましい)")
    return R


def _fill_known_src(C):
    k = set()
    if C.oracle:
        k |= {r["material"] for r in C.oracle["records"] if r["material"]}
    if C.manifest:
        k |= set(C.manifest.get("materials", {}).keys())
    if C.expected:
        for case in C.expected.get("cases", {}).values():
            k |= set((case.get("materials") or {}).keys())
        k |= set((C.expected.get("include_hidden") or {}).get("materials", {}).keys())
    C.known_src = k


def check_output_layout(C):
    """出力フォルダの構成: <名前>.pmx / textures/ / 変換レポート.txt / report.json、モデル名"""
    R = C.R
    probs = []
    txt = os.path.join(C.out_dir, "変換レポート.txt")
    if not os.path.isfile(txt) or os.path.getsize(txt) == 0:
        probs.append("変換レポート.txt が無い/空")
    else:
        try:
            with open(txt, "rb") as f:
                body = f.read(8_000_000)
            body.decode("utf-8-sig")
        except UnicodeDecodeError:
            probs.append("変換レポート.txt が UTF-8 で読めない(メモ帳で文字化けする)")
    if not os.path.isfile(os.path.join(C.out_dir, "report.json")):
        probs.append("report.json が無い")
    has_tex = any(f.raw is not None and f.raw["textures"] for f in C.files)
    if has_tex and not os.path.isdir(os.path.join(C.out_dir, "textures")):
        probs.append("textures/ フォルダが無い")
    for f in C.files:
        if os.path.realpath(f.dir) != os.path.realpath(C.out_dir):
            probs.append(f"{f.name} が出力フォルダの直下にない")
    ro = C.report.get("out_dir")
    if isinstance(ro, str) and os.path.realpath(ro) != os.path.realpath(C.out_dir):
        probs.append(f"report.out_dir={ro!r} ≠ 実際の出力フォルダ")
    R.check("R03.output_layout", not probs, "出力フォルダ: PMX / textures / 変換レポート.txt(UTF-8) / report.json が揃っている", "; ".join(probs))
    names = [f.raw["name"] for f in C.files if f.raw is not None]
    R.check("R03.model_name", all(n.strip() for n in names), f"モデル名あり: {names[:2]}", "PMX のモデル名が空", level="WARN")


def _faces_ok(pf):
    """面が範囲内で、材質ごとの面数の合計が全体と一致するか(以降の判定が配列の範囲外アクセスをしないための前提)"""
    raw = pf.raw
    if raw is None:
        return False
    if raw["n_faces"] and raw["max_face_index"] >= raw["n_vertices"]:
        return False
    return sum(m["index_count"] for m in raw["materials"]) == raw["n_faces"] * 3 and all(m["index_count"] % 3 == 0 and m["index_count"] >= 0 for m in raw["materials"])


def parse_args(argv=None):
    argv = sys.argv if argv is None else argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    p = argparse.ArgumentParser(prog="check_pmx_v2")
    p.add_argument("--scene", choices=["test_stage", "realistic", "big"], required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--blend", default=None)
    p.add_argument("--expected", default=os.path.join(_HERE, "expected_v2.json"))
    p.add_argument("--manifest", default=None)
    p.add_argument("--grade", required=True)
    p.add_argument("--report", default=None)
    p.add_argument("--require-a-reader", action="store_true")
    p.add_argument("--skip-oracle-reader", action="store_true")
    p.add_argument("--skip-geometry", action="store_true", help=".blend との幾何の突き合わせを省略(巨大シーン用)")
    p.add_argument("--options", default="{}", help="変換時のオプション(JSON): part_bones, part_morphs, scale, include_hidden, split, edge")
    return p.parse_args(rest)


def main():
    a = parse_args()
    C = Ctx()
    C.scene = a.scene
    C.out_dir = os.path.abspath(a.out_dir)
    C.require_a_reader = a.require_a_reader
    C.skip_oracle_reader = a.skip_oracle_reader
    C.options.update(json.loads(a.options))
    rp = a.report or os.path.join(C.out_dir, "report.json")
    if not os.path.isfile(rp):
        C.R.add("R00.report_exists", "FAIL", f"report.json がありません: {rp}")
        return finish(C, a)
    with open(rp, encoding="utf-8") as f:
        C.report = json.load(f)
    if a.scene == "test_stage" and os.path.isfile(a.expected):
        with open(a.expected, encoding="utf-8") as f:
            C.expected = json.load(f)
        for k, v in (C.expected.get("options") or {}).items():
            C.options.setdefault(k, v)
    mp = a.manifest
    if a.scene == "realistic":
        mp = mp or (os.path.splitext(a.blend)[0] + ".manifest.json" if a.blend else None)
        if mp and os.path.isfile(mp):
            with open(mp, encoding="utf-8") as f:
                C.manifest = json.load(f)
        else:
            C.R.add("R00.manifest", "FAIL", f"manifest が見つかりません: {mp}")
    C.image_loader = make_image_loader()
    if a.blend and not a.skip_geometry:
        import bpy
        import s2p_oracle
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
        C.oracle = s2p_oracle.compute_expected(bpy.context, include_hidden=bool(C.options.get("include_hidden")))
        C.origins = C.oracle.get("origins", {})
        C.image_loader = make_image_loader()
    elif a.blend:
        import bpy
        import s2p_oracle
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(a.blend))
        cache = {}
        C.origins = {o.name: list(s2p_oracle.world_matrix(o, cache).translation) for o in bpy.data.objects}
    run_all(C)
    return finish(C, a)


def finish(C, a):
    C.R.print_report()
    C.R.save(a.grade, scene=C.scene, out_dir=C.out_dir)
    s = C.R.summary()
    print(f"[check_pmx_v2] {C.scene}: PASS={s['PASS']} FAIL={s['FAIL']} WARN={s['WARN']} INFO={s['INFO']} SKIP={s['SKIP']}")
    return 1 if s["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
