# -*- coding: utf-8 -*-
"""
s2p_testlib.py
--------------
v0.2 のテスト(check_pmx_v2.py / diff_vs_v01.py / selftest_checker.py)が共有する道具。
stage2pmx 本体のコードは「担当Aの pmx_reader.py を読み込む」ところ以外では一切使わない。

含むもの:
  Results         … 判定結果の入れ物(PASS/FAIL/WARN/INFO/SKIP)と一覧表示・JSON保存
  parse_pmx_raw   … PMX 2.0 を struct/numpy だけで厳密に読む独立パーサ(ファイルの末尾まで一致するか、
                    UTF-16LE を厳密にデコードできるか、全頂点 BDEF1 か等を見る)。テストの「3人目の読み手」
  load_oracle     … MMD Tools の reader (mmd_tools.core.pmx.load) で読んで、共通形式に直す(オラクル)
  load_a_reader   … 担当Aの stage2pmx/pmx_reader.py で読んで、共通形式に直す
  compare_models  … 2つの共通形式が一致するか
"""

import importlib
import json
import math
import os
import struct
import sys
import types

import numpy as np

# 作業場所は S2P_SCRATCH(未指定なら一時フォルダの s2p_scratch/)。MMD Tools のソースの場所は S2P_MMD_TOOLS_PATH で変えられる
_SCRATCH = os.environ.get("S2P_SCRATCH") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "s2p_scratch")
MMD_TOOLS_PARENT_DIR = os.environ.get("S2P_MMD_TOOLS_PATH") or os.path.join(_SCRATCH, "blender_mmd_tools")
# 答え合わせ(MMD Tools の reader)を使わずに回す指定。MMD Tools のソースが手元に無いときだけ、run_tests_v2.sh に S2P_NO_ORACLE=1 を付ける。
# このとき MMD Tools と突き合わせる項目は「合格」にならず SKIP になり、一覧表の最後にも「答え合わせ未実施」と出る(黙って合格にはしない)
NO_ORACLE = os.environ.get("S2P_NO_ORACLE") == "1"


def oracle_source_present(parent=None):
    """答え合わせ用の MMD Tools のソース(core/pmx/__init__.py)が実際にあるか。フォルダだけ残っていて中身が消えている場合も『無い』と判定する。"""
    return os.path.isfile(os.path.join(parent or MMD_TOOLS_PARENT_DIR, "mmd_tools", "core", "pmx", "__init__.py"))


TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
STAGE2PMX_DIR = os.path.join(os.path.dirname(TESTS_DIR), "stage2pmx")

STATUS_ORDER = ["FAIL", "WARN", "PASS", "INFO", "SKIP"]


# ---------------------------------------------------------------------------
# 結果の入れ物
# ---------------------------------------------------------------------------

class Results:
    def __init__(self, suite=""):
        self.suite = suite
        self.items = []

    def add(self, check_id, status, message="", **detail):
        assert status in STATUS_ORDER, status
        self.items.append({"id": check_id, "status": status, "message": message, **({"detail": detail} if detail else {})})

    def check(self, check_id, cond, ok_msg="", ng_msg="", level="FAIL", **detail):
        """cond が真なら PASS、偽なら level(FAIL か WARN)"""
        if cond:
            self.add(check_id, "PASS", ok_msg, **detail)
        else:
            self.add(check_id, level, ng_msg or ok_msg, **detail)
        return bool(cond)

    def summary(self):
        s = {k: 0 for k in STATUS_ORDER}
        for it in self.items:
            s[it["status"]] += 1
        return s

    def failed_ids(self):
        return [it["id"] for it in self.items if it["status"] == "FAIL"]

    def has(self, check_id, status=None):
        return any(it["id"] == check_id and (status is None or it["status"] == status) for it in self.items)

    def to_dict(self, **extra):
        d = {"suite": self.suite, "summary": self.summary(), "items": self.items}
        d.update(extra)
        return d

    def save(self, path, **extra):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(**extra), f, ensure_ascii=False, indent=2, default=_json_default)

    def print_report(self, show=("FAIL", "WARN"), limit=200, file=None):
        out = file or sys.stdout
        s = self.summary()
        print(f"[{self.suite}] summary: " + " ".join(f"{k}={v}" for k, v in s.items()), file=out)
        n = 0
        for st in show:
            for it in self.items:
                if it["status"] == st:
                    n += 1
                    if n > limit:
                        print("  ... (省略)", file=out)
                        return
                    print(f"  {st} [{it['id']}] {it['message']}", file=out)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


# ---------------------------------------------------------------------------
# PMX 独立パーサ(struct / numpy だけ)
# ---------------------------------------------------------------------------

class RawPmxError(Exception):
    pass


class _Cur:
    def __init__(self, data):
        self.d = data
        self.p = 0

    def need(self, n):
        if self.p + n > len(self.d):
            raise RawPmxError(f"ファイルが途中で終わっています(位置 {self.p}, 必要 {n} バイト, 全体 {len(self.d)})")

    def u1(self):
        self.need(1)
        v = self.d[self.p]
        self.p += 1
        return v

    def s1(self):
        v = self.u1()
        return v - 256 if v >= 128 else v

    def fmt(self, f):
        n = struct.calcsize(f)
        self.need(n)
        v = struct.unpack_from(f, self.d, self.p)
        self.p += n
        return v

    def i4(self):
        return self.fmt("<i")[0]

    def f4(self):
        return self.fmt("<f")[0]

    def text(self, enc):
        n = self.i4()
        if n < 0:
            raise RawPmxError(f"文字列の長さが負です: {n}")
        self.need(n)
        b = self.d[self.p:self.p + n]
        self.p += n
        try:
            return b.decode(enc, errors="strict")
        except UnicodeDecodeError as exc:
            raise RawPmxError(f"文字列を {enc} として厳密にデコードできません: {exc}")

    def idx(self, size, signed):
        f = {1: "b", 2: "h", 4: "i"}[size] if signed else {1: "B", 2: "H", 4: "I"}[size]
        return self.fmt("<" + f)[0]


def parse_pmx_raw(path, want_arrays=True):
    """PMX 2.0 を読む。戻り値は dict(下記)。壊れていれば RawPmxError を投げる。
    header, name/comment, positions/normals/uvs/bone_idx/edge_scale/weight_types, faces(ファイル順),
    textures(生の文字列), materials, bones, morphs, display, rigid_count, joint_count, eof_ok
    """
    with open(path, "rb") as f:
        data = f.read()
    c = _Cur(data)
    sig = data[:4]
    if sig != b"PMX ":
        raise RawPmxError(f"先頭4バイトが 'PMX ' ではありません: {sig!r}")
    c.p = 4
    ver = c.f4()
    ng = c.u1()
    if ng != 8:
        raise RawPmxError(f"グローバル情報の個数が 8 ではありません: {ng}")
    g = [c.u1() for _ in range(ng)]
    header = {
        "version": ver, "encoding_flag": g[0], "additional_uv": g[1],
        "vertex_index_size": g[2], "texture_index_size": g[3], "material_index_size": g[4],
        "bone_index_size": g[5], "morph_index_size": g[6], "rigid_index_size": g[7],
    }
    if g[0] not in (0, 1):
        raise RawPmxError(f"エンコード指定が不正: {g[0]}")
    for k in ("vertex_index_size", "texture_index_size", "material_index_size", "bone_index_size", "morph_index_size", "rigid_index_size"):
        if header[k] not in (1, 2, 4):
            raise RawPmxError(f"{k} が 1/2/4 以外: {header[k]}")
    enc = "utf-16-le" if g[0] == 0 else "utf-8"
    out = {"header": header, "enc": enc}
    out["name"] = c.text(enc)
    out["name_e"] = c.text(enc)
    out["comment"] = c.text(enc)
    out["comment_e"] = c.text(enc)

    # 頂点
    nv = c.i4()
    if nv < 0:
        raise RawPmxError("頂点数が負")
    auv = header["additional_uv"]
    bsz = header["bone_index_size"]
    bone_dt = {1: "<i1", 2: "<i2", 4: "<i4"}[bsz]
    fields = [("co", "<f4", (3,)), ("n", "<f4", (3,)), ("uv", "<f4", (2,))]
    if auv:
        fields.append(("auv", "<f4", (auv, 4)))
    fields += [("w", "u1"), ("b0", bone_dt), ("edge", "<f4")]
    dt = np.dtype(fields)           # 詰め(パディング無し)
    stride = dt.itemsize
    c.need(stride * nv)
    varr = np.frombuffer(data, dtype=dt, count=nv, offset=c.p)
    c.p += stride * nv
    wt = np.unique(varr["w"]) if nv else np.array([], dtype=np.uint8)
    out["weight_types"] = sorted(int(x) for x in wt)
    if any(x != 0 for x in out["weight_types"]):
        raise RawPmxError(f"BDEF1 以外のウェイト型が含まれます(型: {out['weight_types']})。固定長前提のため以降を読めません")
    out["n_vertices"] = nv
    if want_arrays:
        out["positions"] = varr["co"].astype(np.float32)
        out["normals"] = varr["n"].astype(np.float32)
        out["uvs"] = varr["uv"].astype(np.float32)
        out["bone_idx"] = varr["b0"].astype(np.int32)
        out["edge_scale"] = varr["edge"].astype(np.float32)

    # 面
    ni = c.i4()
    if ni < 0 or ni % 3 != 0:
        raise RawPmxError(f"面の頂点インデックス数が3の倍数ではありません: {ni}")
    vsz = header["vertex_index_size"]
    vdt = {1: "<u1", 2: "<u2", 4: "<u4"}[vsz]
    c.need(vsz * ni)
    farr = np.frombuffer(data, dtype=vdt, count=ni, offset=c.p).astype(np.int64)
    c.p += vsz * ni
    out["n_faces"] = ni // 3
    out["faces"] = farr.reshape(-1, 3)   # ファイルの並びのまま(a,b,c)
    out["max_face_index"] = int(farr.max()) if ni else -1

    # テクスチャ
    nt = c.i4()
    tex = [c.text(enc) for _ in range(nt)]
    out["textures"] = tex

    # 材質
    tsz = header["texture_index_size"]
    nm = c.i4()
    mats = []
    for _ in range(nm):
        m = {}
        m["name"] = c.text(enc)
        m["name_e"] = c.text(enc)
        m["diffuse"] = c.fmt("<4f")
        m["specular"] = c.fmt("<3f")
        m["shininess"] = c.f4()
        m["ambient"] = c.fmt("<3f")
        fl = c.u1()
        m["flags"] = fl
        m["double_sided"] = bool(fl & 1)
        m["ground_shadow"] = bool(fl & 2)
        m["self_shadow_map"] = bool(fl & 4)
        m["self_shadow"] = bool(fl & 8)
        m["edge"] = bool(fl & 16)
        m["edge_color"] = c.fmt("<4f")
        m["edge_size"] = c.f4()
        m["texture"] = c.idx(tsz, True)
        m["sphere"] = c.idx(tsz, True)
        m["sphere_mode"] = c.s1()
        toon_flag = c.u1()
        m["toon_shared"] = (toon_flag == 1)
        if toon_flag not in (0, 1):
            raise RawPmxError(f"トゥーンの共有フラグが 0/1 以外: {toon_flag}")
        m["toon"] = c.s1() if toon_flag == 1 else c.idx(tsz, True)
        m["memo"] = c.text(enc)
        m["index_count"] = c.i4()
        mats.append(m)
    out["materials"] = mats

    # ボーン
    bsz = header["bone_index_size"]
    nb = c.i4()
    bones = []
    for _ in range(nb):
        b = {}
        b["name"] = c.text(enc)
        b["name_e"] = c.text(enc)
        b["position"] = c.fmt("<3f")
        b["parent"] = c.idx(bsz, True)
        b["layer"] = c.i4()
        fl = c.fmt("<H")[0]
        b["flags"] = fl
        if fl & 0x0001:
            b["tail_bone"] = c.idx(bsz, True)
        else:
            b["tail_offset"] = c.fmt("<3f")
        b["rotatable"] = bool(fl & 0x0002)
        b["movable"] = bool(fl & 0x0004)
        b["visible"] = bool(fl & 0x0008)
        b["operable"] = bool(fl & 0x0010)
        b["ik"] = bool(fl & 0x0020)
        if fl & 0x0300:
            b["grant"] = (c.idx(bsz, True), c.f4())
        if fl & 0x0400:
            b["fixed_axis"] = c.fmt("<3f")
        if fl & 0x0800:
            b["local_axes"] = c.fmt("<6f")
        if fl & 0x2000:
            b["external_parent"] = c.i4()
        if fl & 0x0020:
            tgt = c.idx(bsz, True)
            c.i4()
            c.f4()
            nl = c.i4()
            for _ in range(nl):
                c.idx(bsz, True)
                if c.u1():
                    c.fmt("<6f")
        bones.append(b)
    out["bones"] = bones

    # モーフ
    msz = header["morph_index_size"]
    mtsz = header["material_index_size"]
    nmo = c.i4()
    morphs = []
    for _ in range(nmo):
        mo = {}
        mo["name"] = c.text(enc)
        mo["name_e"] = c.text(enc)
        mo["panel"] = c.s1()
        mo["type"] = c.s1()
        cnt = c.i4()
        offs = []
        for _ in range(cnt):
            t = mo["type"]
            if t == 0:
                offs.append({"morph": c.idx(msz, True), "rate": c.f4()})
            elif t == 1:
                offs.append({"vertex": c.idx(vsz, False), "offset": c.fmt("<3f")})
            elif t == 2:
                offs.append({"bone": c.idx(bsz, True), "move": c.fmt("<3f"), "rot": c.fmt("<4f")})
            elif t in (3, 4, 5, 6, 7):
                offs.append({"vertex": c.idx(vsz, False), "offset": c.fmt("<4f")})
            elif t == 8:
                o = {"material": c.idx(mtsz, True), "operation": c.s1()}
                o["diffuse"] = c.fmt("<4f")
                o["specular"] = c.fmt("<3f")
                o["shininess"] = c.f4()
                o["ambient"] = c.fmt("<3f")
                o["edge_color"] = c.fmt("<4f")
                o["edge_size"] = c.f4()
                o["texture_factor"] = c.fmt("<4f")
                o["sphere_factor"] = c.fmt("<4f")
                o["toon_factor"] = c.fmt("<4f")
                offs.append(o)
            else:
                raise RawPmxError(f"未対応のモーフ型: {t}")
        mo["offsets"] = offs
        morphs.append(mo)
    out["morphs"] = morphs

    # 表示枠
    nd = c.i4()
    disp = []
    for _ in range(nd):
        d = {}
        d["name"] = c.text(enc)
        d["name_e"] = c.text(enc)
        d["special"] = bool(c.u1())
        cnt = c.i4()
        items = []
        for _ in range(cnt):
            t = c.u1()
            if t == 0:
                items.append((0, c.idx(bsz, True)))
            elif t == 1:
                items.append((1, c.idx(msz, True)))
            else:
                raise RawPmxError(f"表示枠の要素種別が不正: {t}")
        d["items"] = items
        disp.append(d)
    out["display"] = disp

    # 剛体・ジョイント(0個のはず。0個でなくても読み飛ばせないので個数だけ記録して終了位置判定は諦める)
    rsz = header["rigid_index_size"]
    nr = c.i4()
    out["rigid_count"] = nr
    if nr == 0:
        nj = c.i4()
        out["joint_count"] = nj
        out["eof_ok"] = (c.p == len(data) and nj == 0)
    else:
        out["joint_count"] = None
        out["eof_ok"] = False
    out["file_size"] = len(data)
    out["end_pos"] = c.p
    return out


def expected_index_size(count, signed):
    """MMD Tools(core/pmx Header.__getIndexSize)と同じ規則: 符号付きは 128/32768 未満で 1/2 バイト、
    符号なし(頂点)は 256/65536 未満で 1/2 バイト、それ以上は 4 バイト"""
    s = 2 if signed else 1
    if (1 << 8) / s > count:
        return 1
    if (1 << 16) / s > count:
        return 2
    return 4


def index_size_sufficient(count, size, signed):
    """そのバイト数で count 個(番号 0..count-1 と、符号付きなら -1)を表せるか"""
    maxi = count - 1
    if signed:
        return maxi <= (1 << (8 * size - 1)) - 1
    return maxi <= (1 << (8 * size)) - 1


# ---------------------------------------------------------------------------
# 共通形式
# ---------------------------------------------------------------------------

def _mat_from_mmd(m, textures_raw_count):
    return {
        "name": m.name, "name_e": m.name_e, "diffuse": tuple(float(x) for x in m.diffuse),
        "specular": tuple(float(x) for x in m.specular), "shininess": float(m.shininess),
        "ambient": tuple(float(x) for x in m.ambient), "double_sided": bool(m.is_double_sided),
        "ground_shadow": bool(m.enabled_drop_shadow), "self_shadow_map": bool(m.enabled_self_shadow_map),
        "self_shadow": bool(m.enabled_self_shadow), "edge": bool(m.enabled_toon_edge),
        "edge_color": tuple(float(x) for x in m.edge_color), "edge_size": float(m.edge_size),
        "texture": int(m.texture), "sphere": int(m.sphere_texture), "sphere_mode": int(m.sphere_texture_mode),
        "toon_shared": bool(m.is_shared_toon_texture), "toon": int(m.toon_texture),
        "memo": m.comment, "face_count": int(m.vertex_count) // 3,
    }


def install_opencc_stub():
    if "opencc" in sys.modules:
        return
    op = types.ModuleType("opencc")
    op.OpenCC = lambda *a, **k: None
    sys.modules["opencc"] = op


def load_mmd_tools_pmx_module():
    """MMD Tools の core.pmx を import(Blender の中で、テストの答え合わせにだけ使う)"""
    install_opencc_stub()
    if MMD_TOOLS_PARENT_DIR not in sys.path:
        sys.path.insert(0, MMD_TOOLS_PARENT_DIR)
    import mmd_tools  # noqa: F401
    from mmd_tools.core import pmx as pmx_mod
    return pmx_mod


def load_oracle(path):
    """MMD Tools の reader で読んで共通形式にする。faces はファイルの並び(a,b,c)に直す
    (MMD Tools は読み込み時に各三角形を (c,b,a) に並べ替えて持っている)"""
    pmx_mod = load_mmd_tools_pmx_module()
    m = pmx_mod.load(path)
    pdir = os.path.dirname(os.path.abspath(path))
    pos = np.array([v.co for v in m.vertices], dtype=np.float32).reshape(-1, 3)
    nor = np.array([v.normal for v in m.vertices], dtype=np.float32).reshape(-1, 3)
    uv = np.array([v.uv for v in m.vertices], dtype=np.float32).reshape(-1, 2)
    bidx = np.array([v.weight.bones[0] if v.weight.bones else -1 for v in m.vertices], dtype=np.int32)
    wtypes = sorted({int(v.weight.type) for v in m.vertices})
    edge = np.array([v.edge_scale for v in m.vertices], dtype=np.float32)
    faces = np.array([(f[2], f[1], f[0]) for f in m.faces], dtype=np.int64).reshape(-1, 3)
    tex = []
    for t in m.textures:
        p = t.path
        if os.path.isabs(p):
            try:
                p = os.path.relpath(p, pdir)
            except ValueError:
                pass
        tex.append(p.replace(os.sep, "\\"))
    mats = [_mat_from_mmd(x, len(tex)) for x in m.materials]
    bones = [{"name": b.name, "position": tuple(float(x) for x in b.location), "parent": -1 if b.parent is None else int(b.parent),
              "layer": int(b.transform_order), "rotatable": bool(b.isRotatable), "movable": bool(b.isMovable),
              "visible": bool(b.visible), "operable": bool(b.isControllable)} for b in m.bones]
    morphs = []
    for mo in m.morphs:
        offs = []
        if mo.__class__.__name__ == "MaterialMorph":
            for o in mo.offsets:
                offs.append({"material": int(o.index), "operation": int(o.offset_type), "diffuse": tuple(o.diffuse_offset),
                             "specular": tuple(o.specular_offset), "shininess": float(o.shininess_offset), "ambient": tuple(o.ambient_offset),
                             "edge_color": tuple(o.edge_color_offset), "edge_size": float(o.edge_size_offset),
                             "texture_factor": tuple(o.texture_factor), "sphere_factor": tuple(o.sphere_texture_factor),
                             "toon_factor": tuple(o.toon_texture_factor)})
        morphs.append({"name": mo.name, "panel": int(mo.category), "kind": mo.__class__.__name__, "offsets": offs})
    disp = [{"name": d.name, "special": bool(d.isSpecial), "items": [(int(a), int(b)) for a, b in d.data]} for d in m.display]
    return {"source": "mmdtools", "name": m.name, "comment": m.comment, "positions": pos, "normals": nor, "uvs": uv,
            "bone_idx": bidx, "weight_types": wtypes, "edge_scale": edge, "faces": faces, "textures": tex,
            "materials": mats, "bones": bones, "morphs": morphs, "display": disp,
            "header": {"vertex_index_size": m.header.vertex_index_size, "texture_index_size": m.header.texture_index_size,
                       "material_index_size": m.header.material_index_size, "bone_index_size": m.header.bone_index_size,
                       "morph_index_size": m.header.morph_index_size, "additional_uv": m.header.additional_uvs,
                       "encoding": m.header.encoding.charset}}


def _import_a_reader():
    """担当Aの pmx_reader.py を、stage2pmx/__init__.py(bpyを読む)を通さずに import する"""
    pkg_name = "_s2p_pmxio"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [STAGE2PMX_DIR]
        sys.modules[pkg_name] = pkg
    return importlib.import_module(pkg_name + ".pmx_reader")


def a_reader_available():
    return os.path.isfile(os.path.join(STAGE2PMX_DIR, "pmx_reader.py"))


def load_a_reader(path):
    """担当Aの reader で読んで共通形式にする。API は『PmxModel(pmx_model.py)を返す関数』と仮定し、
    関数名は read_pmx / load_pmx / load / read のどれかを探す。"""
    mod = _import_a_reader()
    fn = None
    for name in ("read_pmx", "load_pmx", "load", "read"):
        fn = getattr(mod, name, None)
        if callable(fn):
            break
    if fn is None:
        raise RuntimeError("pmx_reader.py に read_pmx / load_pmx / load / read のどれも見つかりません")
    pm = fn(path)
    if isinstance(pm, tuple):
        pm = pm[0]
    pdir = os.path.dirname(os.path.abspath(path))
    mats = []
    for m in pm.materials:
        mats.append({"name": m.name, "name_e": m.name_e, "diffuse": tuple(float(x) for x in m.diffuse),
                     "specular": tuple(float(x) for x in m.specular), "shininess": float(m.shininess),
                     "ambient": tuple(float(x) for x in m.ambient), "double_sided": bool(m.double_sided),
                     "ground_shadow": bool(m.ground_shadow), "self_shadow_map": bool(m.self_shadow_map),
                     "self_shadow": bool(m.self_shadow), "edge": bool(m.edge), "edge_color": tuple(float(x) for x in m.edge_color),
                     "edge_size": float(m.edge_size), "texture": int(m.texture), "sphere": int(m.sphere),
                     "sphere_mode": int(m.sphere_mode), "toon_shared": bool(m.toon_shared), "toon": int(m.toon),
                     "memo": m.memo, "face_count": int(m.face_count)})
    bones = [{"name": b.name, "position": tuple(float(x) for x in b.position), "parent": int(b.parent), "layer": int(b.layer),
              "rotatable": bool(b.rotatable), "movable": bool(b.movable), "visible": bool(b.visible), "operable": bool(b.operable)}
             for b in pm.bones]
    morphs = []
    for mo in pm.morphs:
        offs = []
        for o in mo.offsets:
            offs.append({"material": int(o.material), "operation": int(o.operation), "diffuse": tuple(o.diffuse),
                         "specular": tuple(o.specular), "shininess": float(o.shininess), "ambient": tuple(o.ambient),
                         "edge_color": tuple(o.edge_color), "edge_size": float(o.edge_size),
                         "texture_factor": tuple(o.texture_factor), "sphere_factor": tuple(o.sphere_factor),
                         "toon_factor": tuple(o.toon_factor)})
        morphs.append({"name": mo.name, "panel": int(mo.panel), "kind": "MaterialMorph", "offsets": offs})
    disp = [{"name": d.name, "special": bool(d.special), "items": [(int(a), int(b)) for a, b in d.items]} for d in pm.display_frames]
    return {"source": "a_reader", "name": pm.name, "comment": pm.comment,
            "positions": np.asarray(pm.positions, dtype=np.float32).reshape(-1, 3),
            "normals": np.asarray(pm.normals, dtype=np.float32).reshape(-1, 3),
            "uvs": np.asarray(pm.uvs, dtype=np.float32).reshape(-1, 2),
            "bone_idx": np.asarray(pm.bone_indices, dtype=np.int32).reshape(-1),
            "weight_types": [0], "edge_scale": float(pm.edge_scale),
            "faces": np.asarray(pm.faces, dtype=np.int64).reshape(-1, 3),
            "textures": [t.replace("/", "\\") if False else t for t in pm.textures],
            "materials": mats, "bones": bones, "morphs": morphs, "display": disp, "header": {}}


def _close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def _seq_close(a, b, tol):
    a = list(a)
    b = list(b)
    return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))


def compare_models(a, b, tol=1e-5, max_report=12):
    """共通形式 a, b を比べて、食い違いのメッセージのリストを返す(空なら一致)"""
    diffs = []

    def note(msg):
        if len(diffs) < max_report:
            diffs.append(msg)

    for key in ("positions", "normals", "uvs"):
        x, y = a[key], b[key]
        if x.shape != y.shape:
            note(f"{key}: 形が違う {x.shape} vs {y.shape}")
        elif x.size and not np.allclose(x, y, atol=tol, rtol=0):
            bad = int(np.argwhere(~np.isclose(x, y, atol=tol, rtol=0))[0][0])
            note(f"{key}: 値が違う(最初の不一致は頂点 {bad}: {x[bad]} vs {y[bad]})")
    if not np.array_equal(a["bone_idx"], b["bone_idx"]):
        note("bone_idx: 値が違う")
    if a["faces"].shape != b["faces"].shape or not np.array_equal(a["faces"], b["faces"]):
        note(f"faces: 違う({a['faces'].shape} vs {b['faces'].shape})")
    if a["textures"] != b["textures"]:
        note(f"textures: 違う({a['textures'][:3]}... vs {b['textures'][:3]}...)")
    if len(a["materials"]) != len(b["materials"]):
        note(f"材質数: {len(a['materials'])} vs {len(b['materials'])}")
    else:
        for i, (m1, m2) in enumerate(zip(a["materials"], b["materials"])):
            for k, v1 in m1.items():
                v2 = m2[k]
                if k in ("diffuse", "specular", "ambient", "edge_color"):
                    ok = _seq_close(v1, v2, 1e-6)
                elif k in ("shininess", "edge_size"):
                    ok = _close(v1, v2, 1e-6)
                else:
                    ok = v1 == v2
                if not ok:
                    note(f"材質[{i}] {m1['name']!r}.{k}: {v1!r} vs {v2!r}")
    if len(a["bones"]) != len(b["bones"]):
        note(f"ボーン数: {len(a['bones'])} vs {len(b['bones'])}")
    else:
        for i, (b1, b2) in enumerate(zip(a["bones"], b["bones"])):
            for k in ("name", "parent", "layer", "rotatable", "movable", "visible", "operable"):
                if b1[k] != b2[k]:
                    note(f"ボーン[{i}] {b1['name']!r}.{k}: {b1[k]!r} vs {b2[k]!r}")
            if not _seq_close(b1["position"], b2["position"], 1e-5):
                note(f"ボーン[{i}].position: {b1['position']} vs {b2['position']}")
    if len(a["morphs"]) != len(b["morphs"]):
        note(f"モーフ数: {len(a['morphs'])} vs {len(b['morphs'])}")
    else:
        for i, (o1, o2) in enumerate(zip(a["morphs"], b["morphs"])):
            if o1["name"] != o2["name"] or o1["panel"] != o2["panel"] or len(o1["offsets"]) != len(o2["offsets"]):
                note(f"モーフ[{i}]: 名前/パネル/オフセット数が違う ({o1['name']!r},{o1['panel']},{len(o1['offsets'])}) vs ({o2['name']!r},{o2['panel']},{len(o2['offsets'])})")
                continue
            for j, (f1, f2) in enumerate(zip(o1["offsets"], o2["offsets"])):
                for k, v1 in f1.items():
                    v2 = f2[k]
                    ok = _seq_close(v1, v2, 1e-6) if isinstance(v1, (tuple, list)) else (_close(v1, v2, 1e-6) if isinstance(v1, float) else v1 == v2)
                    if not ok:
                        note(f"モーフ[{i}].offset[{j}].{k}: {v1!r} vs {v2!r}")
    if len(a["display"]) != len(b["display"]):
        note(f"表示枠数: {len(a['display'])} vs {len(b['display'])}")
    else:
        for i, (d1, d2) in enumerate(zip(a["display"], b["display"])):
            if d1["name"] != d2["name"] or d1["special"] != d2["special"] or list(d1["items"]) != list(d2["items"]):
                note(f"表示枠[{i}]: {d1['name']!r}/{d1['special']}/{len(d1['items'])}項目 vs {d2['name']!r}/{d2['special']}/{len(d2['items'])}項目")
    return diffs


def raw_to_common(raw, path):
    """parse_pmx_raw の結果を共通形式(load_oracle と同じ形)にする。テキスト系の突き合わせ用"""
    mats = []
    for m in raw["materials"]:
        mats.append({"name": m["name"], "name_e": m["name_e"], "diffuse": tuple(m["diffuse"]), "specular": tuple(m["specular"]),
                     "shininess": m["shininess"], "ambient": tuple(m["ambient"]), "double_sided": m["double_sided"],
                     "ground_shadow": m["ground_shadow"], "self_shadow_map": m["self_shadow_map"], "self_shadow": m["self_shadow"],
                     "edge": m["edge"], "edge_color": tuple(m["edge_color"]), "edge_size": m["edge_size"],
                     "texture": m["texture"] if 0 <= m["texture"] < len(raw["textures"]) else -1,
                     "sphere": m["sphere"] if 0 <= m["sphere"] < len(raw["textures"]) else -1,
                     "sphere_mode": m["sphere_mode"], "toon_shared": m["toon_shared"],
                     "toon": m["toon"] if m["toon_shared"] or 0 <= m["toon"] < len(raw["textures"]) else -1,
                     "memo": m["memo"], "face_count": m["index_count"] // 3})
    bones = [{"name": b["name"], "position": tuple(b["position"]), "parent": b["parent"], "layer": b["layer"],
              "rotatable": b["rotatable"], "movable": b["movable"], "visible": b["visible"], "operable": b["operable"]} for b in raw["bones"]]
    morphs = []
    for mo in raw["morphs"]:
        offs = []
        if mo["type"] == 8:
            for o in mo["offsets"]:
                offs.append({"material": o["material"], "operation": o["operation"], "diffuse": tuple(o["diffuse"]), "specular": tuple(o["specular"]),
                             "shininess": o["shininess"], "ambient": tuple(o["ambient"]), "edge_color": tuple(o["edge_color"]),
                             "edge_size": o["edge_size"], "texture_factor": tuple(o["texture_factor"]),
                             "sphere_factor": tuple(o["sphere_factor"]), "toon_factor": tuple(o["toon_factor"])})
        morphs.append({"name": mo["name"], "panel": mo["panel"], "kind": "MaterialMorph" if mo["type"] == 8 else f"type{mo['type']}", "offsets": offs})
    disp = [{"name": d["name"], "special": d["special"], "items": list(d["items"])} for d in raw["display"]]
    return {"source": "raw", "name": raw["name"], "comment": raw["comment"], "positions": raw["positions"], "normals": raw["normals"],
            "uvs": raw["uvs"], "bone_idx": raw["bone_idx"], "weight_types": raw["weight_types"], "edge_scale": raw["edge_scale"],
            "faces": raw["faces"], "textures": list(raw["textures"]), "materials": mats, "bones": bones, "morphs": morphs, "display": disp,
            "header": raw["header"]}


# ---------------------------------------------------------------------------
# 小物
# ---------------------------------------------------------------------------

def cp932_len(name):
    """cp932 でのバイト数。エンコードできない文字があれば UnicodeEncodeError"""
    return len(name.encode("cp932"))


def srgb_encode(c):
    c = max(0.0, min(1.0, float(c)))
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1 / 2.4)) - 0.055


def near_rgb(a, b, tol):
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a[:3], b[:3]))


def material_face_ranges(common_mats):
    """材質ごとの面の範囲 [(start, end), ...] (面=三角形の番号)"""
    out = []
    s = 0
    for m in common_mats:
        out.append((s, s + m["face_count"]))
        s += m["face_count"]
    return out


def face_orientation_ratio(positions, normals, faces):
    """file-order 三角形 (a,b,c) について cross(b-a, c-a) と頂点法線の和の内積が正の割合(縮退面は除く)。
    v0.1(MMD Tools の出力)で 100% になる向きの規約: MMD の PMX 空間での表向き。"""
    if len(faces) == 0:
        return 1.0, 0
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    p = positions.astype(np.float64)
    fn = np.cross(p[b] - p[a], p[c] - p[a])
    ln = np.linalg.norm(fn, axis=1)
    ok = ln > 1e-12
    vn = normals[a].astype(np.float64) + normals[b] + normals[c]
    d = (fn * vn).sum(axis=1)
    n = int(ok.sum())
    if n == 0:
        return 1.0, 0
    return float((d[ok] > 0).mean()), n
