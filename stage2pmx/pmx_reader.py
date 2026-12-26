# PMX 読み込みと厳密検査（MMD Tools に依存しない独立実装）
#
# 公開するもの:
#   load(path) -> PmxFile      PMX 2.0 / 2.1 を最後まで読む（PmxModel としても使える）
#   validate(path, ...) -> List[str]   厳密な検査。問題が無ければ空のリスト
#   texture_file(pmx_path, texture_path) -> str   PMX のテクスチャパスを実ファイルのパスにする
#   PmxFormatError             壊れたファイル（途中で切れている・不正な個数など）
#
# 読めるもの（使わない情報も、バイト位置を狂わせないよう最後まで読み進める）:
#   - 頂点: BDEF1 / BDEF2 / BDEF4 / SDEF / QDEF、追加UV 0〜4、エッジ倍率
#   - 材質（2.1 の描画フラグ含む）、ボーンの全フラグ（IK・付与・軸固定・ローカル軸・外部親）
#   - モーフ全種類（グループ・頂点・ボーン・UV・追加UV・材質・フリップ・インパルス）
#   - 表示枠、剛体、ジョイント（2.1 の全種類）、2.1 のソフトボディ
#
# PmxFile は PmxModel を継承する。PmxModel の項目は次のように埋まる:
#   positions/normals/uvs : float32 の配列    faces : (M, 3) の整数配列（ファイルに書かれた順のまま）
#   bone_indices          : 各頂点の先頭ボーン（BDEF1 ならそのボーン）
#   edge_scale            : 先頭頂点のエッジ倍率（全頂点同じなら共通値。個別の値は edge_scales）
#   materials[i].face_count : 三角形の数（PMX に書かれた面インデックス数 / 3）
#   bones / morphs / materials は、PmxModel の項目に加えて PMX の全情報を持つ継承クラス
#
# 注意: face の向きは PMX に書かれた順のまま返す（MMD Tools の reader は読み込み時に
#       各面の頂点順を反転するが、ここでは反転しない）。
#
# 2.1 のソフトボディ部分は仕様書の記憶に基づく実装で、2.1 の実ファイルでは未検証。
# このファイルは numpy だけに依存する（bpy は使わない）。Python 3.9 以上で動く。

from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from .i18n import T
    from .pmx_model import Bone, DisplayFrame, Material, MaterialMorphOffset, Morph, PmxModel
except ImportError:  # パッケージ外から単体で使う場合
    from i18n import T
    from pmx_model import Bone, DisplayFrame, Material, MaterialMorphOffset, Morph, PmxModel

Vec3 = Tuple[float, float, float]

_SIGNED_DTYPE = {1: np.dtype("i1"), 2: np.dtype("<i2"), 4: np.dtype("<i4")}
_UNSIGNED_DTYPE = {1: np.dtype("u1"), 2: np.dtype("<u2"), 4: np.dtype("<u4")}
_SIGNED_STRUCT = {1: struct.Struct("<b"), 2: struct.Struct("<h"), 4: struct.Struct("<i")}
_UNSIGNED_STRUCT = {1: struct.Struct("<B"), 2: struct.Struct("<H"), 4: struct.Struct("<I")}

_S_I32 = struct.Struct("<i")
_S_F32 = struct.Struct("<f")
_S_U8 = struct.Struct("<B")
_S_I8 = struct.Struct("<b")
_S_U16 = struct.Struct("<H")
_S_VEC3 = struct.Struct("<3f")
_S_VEC4 = struct.Struct("<4f")
_S_MATERIAL = struct.Struct("<4f3ff3fB4ff")          # diffuse..edge_size（65 バイト）
_S_MAT_MORPH = struct.Struct("<b4f3ff3f4ff4f4f4f")   # 材質モーフの 1 件（添字を除く 113 バイト）

# ボーンフラグ
_BONE_FLAG_TAIL_BONE = 0x0001
_BONE_FLAG_ROTATE = 0x0002
_BONE_FLAG_MOVE = 0x0004
_BONE_FLAG_VISIBLE = 0x0008
_BONE_FLAG_OPERABLE = 0x0010
_BONE_FLAG_IK = 0x0020
_BONE_FLAG_GRANT_ROTATE = 0x0100
_BONE_FLAG_GRANT_MOVE = 0x0200
_BONE_FLAG_FIXED_AXIS = 0x0400
_BONE_FLAG_LOCAL_AXIS = 0x0800
_BONE_FLAG_AFTER_PHYSICS = 0x1000
_BONE_FLAG_EXTERNAL_PARENT = 0x2000
_BONE_FLAGS_KNOWN = 0x3F3F        # 0x00C0 と 0xC000 は未定義

_MORPH_KIND_NAMES = {0: "group", 1: "vertex", 2: "bone", 3: "UV", 4: "additional UV1", 5: "additional UV2",
                     6: "additional UV3", 7: "additional UV4", 8: "material", 9: "flip", 10: "impulse"}


class PmxFormatError(ValueError):
    """PMX として最後まで読めないファイル。メッセージにはバイト位置と読んでいた場所が入る。"""


# ---------------------------------------------------------------------------
# 読み込み結果
# ---------------------------------------------------------------------------

@dataclass
class PmxHeader:
    signature: bytes = b"PMX "
    version: float = 2.0
    global_count: int = 8
    encoding: int = 0                 # 0=UTF-16LE 1=UTF-8
    additional_uv: int = 0
    vertex_index_size: int = 1
    texture_index_size: int = 1
    material_index_size: int = 1
    bone_index_size: int = 1
    morph_index_size: int = 1
    rigid_index_size: int = 1

    @property
    def charset(self) -> str:
        return "utf-16-le" if self.encoding == 0 else "utf-8"


@dataclass
class ReadMaterial(Material):
    flags: int = 0                    # 描画フラグの生の値（2.1: 0x20=頂点カラー 0x40=点描画 0x80=線描画）
    index_count: int = 0              # PMX に書かれていた面インデックス数（face_count * 3）


@dataclass
class IKLink:
    bone: int = -1
    limit: Optional[Tuple[Vec3, Vec3]] = None   # (最小角, 最大角)。角度制限なしなら None


@dataclass
class ReadBone(Bone):
    flags: int = 0
    connect_by_bone: bool = False     # True: 接続先をボーン番号で指定（tail_bone）/ False: 座標オフセット（tail_offset）
    tail_bone: int = -1
    grant_rotate: bool = False
    grant_move: bool = False
    grant_parent: int = -1
    grant_rate: float = 0.0
    fixed_axis: Optional[Vec3] = None
    local_x: Optional[Vec3] = None
    local_z: Optional[Vec3] = None
    after_physics: bool = False
    external_key: Optional[int] = None
    is_ik: bool = False
    ik_target: int = -1
    ik_loop: int = 0
    ik_limit_angle: float = 0.0
    ik_links: List[IKLink] = field(default_factory=list)


@dataclass
class ReadMorph(Morph):
    kind: int = 1                     # 0=グループ 1=頂点 2=ボーン 3〜7=UV 8=材質 9=フリップ 10=インパルス
    # 材質モーフ以外の中身（numpy 配列の辞書）:
    #   グループ/フリップ: {"index", "rate"}   頂点: {"index", "offset"(k,3)}
    #   ボーン: {"bone", "translation"(k,3), "rotation"(k,4)}   UV: {"index", "offset"(k,4)}
    #   インパルス: {"rigid", "local", "velocity"(k,3), "torque"(k,3)}
    data: Optional[Dict[str, np.ndarray]] = None
    count: int = 0                    # オフセットの数


@dataclass
class RigidBody:
    name: str = ""
    name_e: str = ""
    bone: int = -1
    group: int = 0
    mask: int = 0
    shape: int = 0                    # 0=球 1=箱 2=カプセル
    size: Vec3 = (0.0, 0.0, 0.0)
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    mass: float = 0.0
    move_damping: float = 0.0
    rotate_damping: float = 0.0
    repulsion: float = 0.0
    friction: float = 0.0
    mode: int = 0                     # 0=ボーン追従 1=物理演算 2=物理演算(ボーン位置合わせ)


@dataclass
class Joint:
    name: str = ""
    name_e: str = ""
    kind: int = 0
    rigid_a: int = -1
    rigid_b: int = -1
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    move_min: Vec3 = (0.0, 0.0, 0.0)
    move_max: Vec3 = (0.0, 0.0, 0.0)
    rotate_min: Vec3 = (0.0, 0.0, 0.0)
    rotate_max: Vec3 = (0.0, 0.0, 0.0)
    spring_move: Vec3 = (0.0, 0.0, 0.0)
    spring_rotate: Vec3 = (0.0, 0.0, 0.0)


@dataclass
class SoftBody:
    name: str = ""
    name_e: str = ""
    shape: int = 0                    # 0=TriMesh 1=Rope
    material: int = -1
    group: int = 0
    no_collision_mask: int = 0
    flags: int = 0
    blink_distance: int = 0
    cluster_count: int = 0
    total_mass: float = 0.0
    collision_margin: float = 0.0
    aero_model: int = 0
    config: Tuple[float, ...] = ()    # 12 個
    cluster: Tuple[float, ...] = ()   # 6 個
    iteration: Tuple[int, ...] = ()   # 4 個
    material_params: Tuple[float, ...] = ()  # 3 個
    anchors: List[Tuple[int, int, int]] = field(default_factory=list)   # (剛体, 頂点, near モード)
    pin_vertices: List[int] = field(default_factory=list)


@dataclass
class PmxFile(PmxModel):
    header: PmxHeader = field(default_factory=PmxHeader)
    path: str = ""
    file_size: int = 0
    trailing_bytes: int = 0                       # 最後のセクションの後ろに余っていたバイト数
    warnings: List[str] = field(default_factory=list)   # 読めたが仕様と合わない点（validate がまとめて使う）
    weight_types: Optional[np.ndarray] = None     # (N,) uint8  0=BDEF1 1=BDEF2 2=BDEF4 3=SDEF 4=QDEF
    weight_bones: Optional[np.ndarray] = None     # (N,4) int32 使わない枠は -1
    weights: Optional[np.ndarray] = None          # (N,4) float32 BDEF2/SDEF は [w, 1-w, 0, 0]
    sdef_c: Optional[np.ndarray] = None           # (N,3) float32。SDEF が 1 つも無ければ None
    sdef_r0: Optional[np.ndarray] = None
    sdef_r1: Optional[np.ndarray] = None
    edge_scales: Optional[np.ndarray] = None      # (N,) float32
    extra_uvs: Optional[np.ndarray] = None        # (N, 追加UV数, 4) float32。追加UV 0 なら None
    rigid_bodies: List[RigidBody] = field(default_factory=list)
    joints: List[Joint] = field(default_factory=list)
    soft_bodies: List[SoftBody] = field(default_factory=list)


# ---------------------------------------------------------------------------
# バイト列を前から読む道具
# ---------------------------------------------------------------------------

class _Cursor:
    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.pos = 0
        self.size = len(buf)
        self.where = T("header")

    def fail(self, message: str) -> "PmxFormatError":
        return PmxFormatError(T("%s (at byte %d, while reading: %s)") % (message, self.pos, self.where))

    def remaining(self) -> int:
        return self.size - self.pos

    def need(self, n: int) -> int:
        if n < 0 or self.pos + n > self.size:
            raise self.fail(T("The file ends unexpectedly (%d more bytes needed, %d bytes left)") % (n, self.remaining()))
        start = self.pos
        self.pos += n
        return start

    def unpack(self, st: struct.Struct):
        return st.unpack_from(self.buf, self.need(st.size))

    def u8(self) -> int:
        return self.unpack(_S_U8)[0]

    def i8(self) -> int:
        return self.unpack(_S_I8)[0]

    def u16(self) -> int:
        return self.unpack(_S_U16)[0]

    def i32(self) -> int:
        return self.unpack(_S_I32)[0]

    def f32(self) -> float:
        return self.unpack(_S_F32)[0]

    def vec3(self) -> Vec3:
        return self.unpack(_S_VEC3)

    def vec4(self):
        return self.unpack(_S_VEC4)

    def count(self, what: str, min_record_bytes: int = 1) -> int:
        """個数を読む。負の値や、残りバイトに収まらない個数は壊れたファイルとして止める。"""
        n = self.i32()
        if n < 0:
            raise self.fail(T("Negative %s count: %d") % (what, n))
        if n * min_record_bytes > self.remaining():
            raise self.fail(T("The %s count %d does not fit in the rest of the file (at least %d bytes each, %d bytes left)")
                            % (what, n, min_record_bytes, self.remaining()))
        return n


class _Sink:
    CAP = 8

    def __init__(self) -> None:
        self._items: List[str] = []
        self._count: Dict[str, int] = {}

    def add(self, kind: str, text: str) -> None:
        n = self._count.get(kind, 0) + 1
        self._count[kind] = n
        if n <= self.CAP:
            self._items.append(text)

    def result(self) -> List[str]:
        out = list(self._items)
        for kind, n in self._count.items():
            if n > self.CAP:
                out.append(T("(%s: %d more omitted)") % (kind, n - self.CAP))
        return out


# ---------------------------------------------------------------------------
# 読み込み本体
# ---------------------------------------------------------------------------

class _Parser:
    def __init__(self, buf: bytes, path: str) -> None:
        self.cur = _Cursor(buf)
        self.hdr = PmxHeader()
        self.pf = PmxFile(name="")
        self.pf.path = path
        self.pf.file_size = len(buf)
        self.warns = _Sink()

    # --- 基本部品 ---------------------------------------------------------

    def index(self, kind: str, signed: bool = True) -> int:
        size = getattr(self.hdr, kind + "_index_size")
        table = _SIGNED_STRUCT if signed else _UNSIGNED_STRUCT
        return self.cur.unpack(table[size])[0]

    def text(self) -> str:
        c = self.cur
        length = c.i32()
        if length < 0 or length > c.remaining():
            raise c.fail(T("Invalid string length %d (%d bytes left)") % (length, c.remaining()))
        start = c.need(length)
        raw = c.buf[start:start + length]
        try:
            return raw.decode(self.hdr.charset)
        except UnicodeDecodeError:
            self.warns.add(T("string"), T("The string at byte %d cannot be decoded as %s.") % (start, self.hdr.charset))
            return raw.decode(self.hdr.charset, errors="replace")

    def warn(self, kind: str, text: str) -> None:
        self.warns.add(kind, text)

    # --- 各セクション -----------------------------------------------------

    def read_header(self) -> None:
        c = self.cur
        c.where = T("header")
        h = self.hdr
        h.signature = bytes(c.buf[c.need(4):c.pos])
        if h.signature[:3] != b"PMX":
            raise c.fail(T("Not a PMX file (the first 4 bytes are %r)") % (h.signature,))
        h.version = c.f32()
        if abs(h.version - 2.0) > 1e-4 and abs(h.version - 2.1) > 1e-4:
            raise c.fail(T("Cannot read PMX version %s (2.0 and 2.1 are supported)") % h.version)
        h.global_count = c.u8()
        if h.global_count < 8:
            raise c.fail(T("The global settings size %d is less than 8 bytes") % h.global_count)
        values = [c.u8() for _ in range(h.global_count)]
        h.encoding, h.additional_uv = values[0], values[1]
        (h.vertex_index_size, h.texture_index_size, h.material_index_size,
         h.bone_index_size, h.morph_index_size, h.rigid_index_size) = values[2:8]
        if h.encoding not in (0, 1):
            raise c.fail(T("Invalid text encoding value %d (0=UTF-16LE, 1=UTF-8)") % h.encoding)
        if h.additional_uv > 4:
            raise c.fail(T("Invalid additional UV count %d (0 to 4)") % h.additional_uv)
        for name, size in ((T("vertex"), h.vertex_index_size), (T("texture"), h.texture_index_size),
                           (T("material"), h.material_index_size), (T("bone"), h.bone_index_size),
                           (T("morph"), h.morph_index_size), (T("rigid body"), h.rigid_index_size)):
            if size not in (1, 2, 4):
                raise c.fail(T("Invalid %s index size %d (must be 1, 2 or 4)") % (name, size))
        self.pf.header = h

    def read_names(self) -> None:
        self.cur.where = T("model name and comment")
        pf = self.pf
        pf.name = self.text()
        pf.name_e = self.text()
        pf.comment = self.text()
        pf.comment_e = self.text()

    def _vertex_dtype(self, wtype: int) -> np.dtype:
        k = self.hdr.additional_uv
        sb = _SIGNED_DTYPE[self.hdr.bone_index_size]
        fields: List[Any] = [("pos", "<f4", (3,)), ("nrm", "<f4", (3,)), ("uv", "<f4", (2,))]
        if k:
            fields.append(("auv", "<f4", (k, 4)))
        fields.append(("wtype", "u1"))
        if wtype == 0:
            fields.append(("b0", sb))
        elif wtype == 1:
            fields += [("b0", sb), ("b1", sb), ("w0", "<f4")]
        elif wtype in (2, 4):
            fields += [("b", sb, (4,)), ("w", "<f4", (4,))]
        else:
            fields += [("b0", sb), ("b1", sb), ("w0", "<f4"), ("c", "<f4", (3,)), ("r0", "<f4", (3,)), ("r1", "<f4", (3,))]
        fields.append(("edge", "<f4"))
        return np.dtype(fields)

    def read_vertices(self) -> None:
        c = self.cur
        c.where = T("vertex")
        pf = self.pf
        h = self.hdr
        k = h.additional_uv
        b = h.bone_index_size
        prefix = 32 + 16 * k                      # 重み種別の直前までのバイト数
        sizes = {0: prefix + 1 + b + 4,
                 1: prefix + 1 + 2 * b + 4 + 4,
                 2: prefix + 1 + 4 * b + 16 + 4,
                 3: prefix + 1 + 2 * b + 4 + 36 + 4,
                 4: prefix + 1 + 4 * b + 16 + 4}
        n = c.count(T("vertex"), sizes[0])
        dtypes = {t: self._vertex_dtype(t) for t in sizes}
        for t, size in sizes.items():
            assert dtypes[t].itemsize == size

        positions = np.empty((n, 3), np.float32)
        normals = np.empty((n, 3), np.float32)
        uvs = np.empty((n, 2), np.float32)
        edges = np.empty(n, np.float32)
        wtypes = np.zeros(n, np.uint8)
        wbones = np.full((n, 4), -1, np.int32)
        weights = np.zeros((n, 4), np.float32)
        auv = np.zeros((n, k, 4), np.float32) if k else None
        sdef = {}

        def fill(sel, rec, t: int, m: int) -> None:
            positions[sel] = rec["pos"]
            normals[sel] = rec["nrm"]
            uvs[sel] = rec["uv"]
            edges[sel] = rec["edge"]
            wtypes[sel] = t
            if k:
                auv[sel] = rec["auv"]
            if t == 0:
                wbones[sel, 0] = rec["b0"]
                weights[sel, 0] = 1.0
            elif t in (1, 3):
                wbones[sel, 0] = rec["b0"]
                wbones[sel, 1] = rec["b1"]
                w0 = rec["w0"]
                weights[sel, 0] = w0
                weights[sel, 1] = np.float32(1.0) - w0
                if t == 3:
                    if not sdef:
                        for key in ("c", "r0", "r1"):
                            sdef[key] = np.zeros((n, 3), np.float32)
                    for key in ("c", "r0", "r1"):
                        sdef[key][sel] = rec[key]
            else:
                wbones[sel] = rec["b"]
                weights[sel] = rec["w"]

        start = c.pos
        raw = np.frombuffer(c.buf, dtype=np.uint8)
        r0 = sizes[0]
        if n == 0:
            pass
        elif start + n * r0 <= c.size and not raw[start:start + n * r0].reshape(n, r0)[:, prefix].any():
            # 全頂点が BDEF1 のとき（このツールの出力）は、固定長として一括で読む
            rec = np.frombuffer(c.buf, dtype=dtypes[0], count=n, offset=start)
            fill(slice(None), rec, 0, n)
            c.pos = start + n * r0
        else:
            size_of = [0] * 256
            for t, size in sizes.items():
                size_of[t] = size
            buf = c.buf
            offsets = np.empty(n, np.int64)
            pos = start
            limit = c.size
            for i in range(n):
                if pos + prefix >= limit:
                    c.pos = pos
                    raise c.fail(T("The file ends unexpectedly at vertex %d") % i)
                size = size_of[buf[pos + prefix]]
                if size == 0:
                    c.pos = pos
                    raise c.fail(T("Vertex %d has an invalid weight type %d (0 to 4)") % (i, buf[pos + prefix]))
                offsets[i] = pos
                pos += size
            if pos > limit:
                c.pos = limit
                raise c.fail(T("The last vertex runs past the end of the file"))
            types = raw[offsets + prefix]
            for t in sizes:
                sel = np.nonzero(types == t)[0]
                if sel.size == 0:
                    continue
                rows = raw[offsets[sel][:, None] + np.arange(sizes[t])]
                rec = np.ascontiguousarray(rows).view(dtypes[t]).reshape(-1)
                fill(sel, rec, t, int(sel.size))
            c.pos = pos

        pf.positions = positions
        pf.normals = normals
        pf.uvs = uvs
        pf.edge_scales = edges
        pf.edge_scale = float(edges[0]) if n else 1.0
        pf.weight_types = wtypes
        pf.weight_bones = wbones
        pf.weights = weights
        pf.bone_indices = wbones[:, 0].copy()
        pf.extra_uvs = auv
        if sdef:
            pf.sdef_c, pf.sdef_r0, pf.sdef_r1 = sdef["c"], sdef["r0"], sdef["r1"]

    def read_faces(self) -> None:
        c = self.cur
        c.where = T("face")
        size = self.hdr.vertex_index_size
        n = c.count(T("face vertex index"), size)
        if n % 3:
            self.warn(T("face"), T("The face vertex index count %d is not a multiple of 3.") % n)
        start = c.need(n * size)
        raw = np.frombuffer(c.buf, dtype=_UNSIGNED_DTYPE[size], count=n, offset=start)
        usable = n - n % 3
        out_dtype = np.int64 if size == 4 else np.int32
        self.pf.faces = raw[:usable].reshape(-1, 3).astype(out_dtype)

    def read_textures(self) -> None:
        c = self.cur
        c.where = T("texture")
        n = c.count(T("texture"), 4)
        self.pf.textures = [self.text() for _ in range(n)]

    def read_materials(self) -> None:
        c = self.cur
        c.where = T("material")
        h = self.hdr
        tex = _SIGNED_STRUCT[h.texture_index_size]
        n = c.count(T("material"), 8 + _S_MATERIAL.size)
        for i in range(n):
            c.where = T("material[%d]") % i
            name = self.text()
            name_e = self.text()
            (d0, d1, d2, d3, s0, s1, s2, shin, a0, a1, a2, flags,
             e0, e1, e2, e3, edge_size) = c.unpack(_S_MATERIAL)
            texture = c.unpack(tex)[0]
            sphere = c.unpack(tex)[0]
            sphere_mode = c.i8()
            toon_flag = c.i8()
            if toon_flag not in (0, 1):
                self.warn(T("material"), T("material[%d]: toon type %d should be 0 or 1.") % (i, toon_flag))
            toon_shared = toon_flag == 1
            toon = c.i8() if toon_shared else c.unpack(tex)[0]
            memo = self.text()
            index_count = c.i32()
            if index_count < 0:
                raise c.fail(T("material[%d]: negative face index count %d") % (i, index_count))
            if index_count % 3:
                self.warn(T("material"), T("material[%d]: face index count %d is not a multiple of 3.") % (i, index_count))
            self.pf.materials.append(ReadMaterial(
                name=name, name_e=name_e,
                diffuse=(d0, d1, d2, d3), specular=(s0, s1, s2), shininess=shin, ambient=(a0, a1, a2),
                double_sided=bool(flags & 1), ground_shadow=bool(flags & 2),
                self_shadow_map=bool(flags & 4), self_shadow=bool(flags & 8), edge=bool(flags & 16),
                edge_color=(e0, e1, e2, e3), edge_size=edge_size,
                texture=texture, sphere=sphere, sphere_mode=sphere_mode,
                toon_shared=toon_shared, toon=toon, memo=memo,
                face_count=index_count // 3, flags=flags, index_count=index_count))

    def read_bones(self) -> None:
        c = self.cur
        c.where = T("bone")
        h = self.hdr
        n = c.count(T("bone"), 8 + 12 + h.bone_index_size + 4 + 2 + min(12, h.bone_index_size))
        for i in range(n):
            c.where = T("bone[%d]") % i
            name = self.text()
            name_e = self.text()
            position = c.vec3()
            parent = self.index("bone")
            layer = c.i32()
            flags = c.u16()
            if flags & ~_BONE_FLAGS_KNOWN:
                self.warn(T("bone"), T("bone[%d] %r has undefined flags 0x%04X.") % (i, name, flags & ~_BONE_FLAGS_KNOWN))
            bone = ReadBone(name=name, name_e=name_e, position=position, parent=parent, layer=layer,
                            rotatable=bool(flags & _BONE_FLAG_ROTATE), movable=bool(flags & _BONE_FLAG_MOVE),
                            visible=bool(flags & _BONE_FLAG_VISIBLE), operable=bool(flags & _BONE_FLAG_OPERABLE),
                            flags=flags)
            if flags & _BONE_FLAG_TAIL_BONE:
                bone.connect_by_bone = True
                bone.tail_bone = self.index("bone")
                bone.tail_offset = (0.0, 0.0, 0.0)
            else:
                bone.tail_offset = c.vec3()
            if flags & (_BONE_FLAG_GRANT_ROTATE | _BONE_FLAG_GRANT_MOVE):
                bone.grant_rotate = bool(flags & _BONE_FLAG_GRANT_ROTATE)
                bone.grant_move = bool(flags & _BONE_FLAG_GRANT_MOVE)
                bone.grant_parent = self.index("bone")
                bone.grant_rate = c.f32()
            if flags & _BONE_FLAG_FIXED_AXIS:
                bone.fixed_axis = c.vec3()
            if flags & _BONE_FLAG_LOCAL_AXIS:
                bone.local_x = c.vec3()
                bone.local_z = c.vec3()
            bone.after_physics = bool(flags & _BONE_FLAG_AFTER_PHYSICS)
            if flags & _BONE_FLAG_EXTERNAL_PARENT:
                bone.external_key = c.i32()
            if flags & _BONE_FLAG_IK:
                bone.is_ik = True
                bone.ik_target = self.index("bone")
                bone.ik_loop = c.i32()
                bone.ik_limit_angle = c.f32()
                link_count = c.count(T("IK link"), h.bone_index_size + 1)
                for _ in range(link_count):
                    link_bone = self.index("bone")
                    has_limit = c.u8()
                    if has_limit not in (0, 1):
                        self.warn(T("bone"), T("bone[%d] %r: IK angle limit flag %d should be 0 or 1.") % (i, name, has_limit))
                    limit = (c.vec3(), c.vec3()) if has_limit else None
                    bone.ik_links.append(IKLink(bone=link_bone, limit=limit))
            self.pf.bones.append(bone)

    def read_morphs(self) -> None:
        c = self.cur
        c.where = T("morph")
        h = self.hdr
        n = c.count(T("morph"), 8 + 1 + 1 + 4)
        vsize, bsize, msize, rsize = (h.vertex_index_size, h.bone_index_size,
                                      h.material_index_size, h.rigid_index_size)
        mph = h.morph_index_size
        for i in range(n):
            c.where = T("morph[%d]") % i
            name = self.text()
            name_e = self.text()
            panel = c.i8()
            kind = c.i8()
            if kind not in _MORPH_KIND_NAMES or (kind > 8 and h.version < 2.05):
                raise c.fail(T("morph[%d] %r: cannot read morph type %d") % (i, name, kind))
            count = c.count(T("morph offset"), 1)
            morph = ReadMorph(name=name, name_e=name_e, panel=panel, kind=kind, count=count)
            if kind == 8:
                for _ in range(count):
                    mat = c.unpack(_SIGNED_STRUCT[msize])[0]
                    (op, d0, d1, d2, d3, s0, s1, s2, shin, a0, a1, a2, e0, e1, e2, e3, esz,
                     t0, t1, t2, t3, p0, p1, p2, p3, o0, o1, o2, o3) = c.unpack(_S_MAT_MORPH)
                    morph.offsets.append(MaterialMorphOffset(
                        material=mat, operation=op, diffuse=(d0, d1, d2, d3), specular=(s0, s1, s2),
                        shininess=shin, ambient=(a0, a1, a2), edge_color=(e0, e1, e2, e3), edge_size=esz,
                        texture_factor=(t0, t1, t2, t3), sphere_factor=(p0, p1, p2, p3),
                        toon_factor=(o0, o1, o2, o3)))
            elif kind in (0, 9):
                dt = np.dtype([("i", _SIGNED_DTYPE[mph]), ("r", "<f4")])
                rec = self._records(dt, count)
                morph.data = {"index": rec["i"].astype(np.int32), "rate": rec["r"].copy()}
            elif kind == 1:
                dt = np.dtype([("i", _UNSIGNED_DTYPE[vsize]), ("o", "<f4", (3,))])
                rec = self._records(dt, count)
                morph.data = {"index": rec["i"].astype(np.int64), "offset": rec["o"].copy()}
            elif kind == 2:
                dt = np.dtype([("b", _SIGNED_DTYPE[bsize]), ("t", "<f4", (3,)), ("r", "<f4", (4,))])
                rec = self._records(dt, count)
                morph.data = {"bone": rec["b"].astype(np.int32), "translation": rec["t"].copy(),
                              "rotation": rec["r"].copy()}
            elif 3 <= kind <= 7:
                dt = np.dtype([("i", _UNSIGNED_DTYPE[vsize]), ("o", "<f4", (4,))])
                rec = self._records(dt, count)
                morph.data = {"index": rec["i"].astype(np.int64), "offset": rec["o"].copy()}
            else:   # 10 インパルス
                dt = np.dtype([("r", _SIGNED_DTYPE[rsize]), ("l", "u1"), ("v", "<f4", (3,)), ("t", "<f4", (3,))])
                rec = self._records(dt, count)
                morph.data = {"rigid": rec["r"].astype(np.int32), "local": rec["l"].copy(),
                              "velocity": rec["v"].copy(), "torque": rec["t"].copy()}
            self.pf.morphs.append(morph)

    def _records(self, dt: np.dtype, count: int) -> np.ndarray:
        c = self.cur
        start = c.need(count * dt.itemsize)
        return np.frombuffer(c.buf, dtype=dt, count=count, offset=start)

    def read_display_frames(self) -> None:
        c = self.cur
        c.where = T("display frame")
        n = c.count(T("display frame"), 8 + 1 + 4)
        for i in range(n):
            c.where = T("display frame[%d]") % i
            name = self.text()
            name_e = self.text()
            special = c.u8()
            if special not in (0, 1):
                self.warn(T("display frame"), T("display frame[%d] %r: special flag %d should be 0 or 1.") % (i, name, special))
            count = c.count(T("display frame item"), 2)
            items: List[Tuple[int, int]] = []
            for _ in range(count):
                kind = c.u8()
                if kind == 0:
                    items.append((0, self.index("bone")))
                elif kind == 1:
                    items.append((1, self.index("morph")))
                else:
                    raise c.fail(T("display frame[%d] %r: invalid item type %d (0=bone, 1=morph)") % (i, name, kind))
            self.pf.display_frames.append(DisplayFrame(name=name, name_e=name_e, special=bool(special), items=items))

    # 剛体・ジョイント・ソフトボディは末尾にある。ここが欠けていても、
    # それまでに読めた内容は返す（警告として残す）。
    def read_physics(self) -> None:
        c = self.cur
        pf = self.pf
        h = self.hdr
        try:
            c.where = T("rigid body")
            n = c.count(T("rigid body"), 8 + h.bone_index_size + 1 + 2 + 1 + 12 * 3 + 20 + 1)
            for i in range(n):
                c.where = T("rigid body[%d]") % i
                name = self.text()
                name_e = self.text()
                bone = self.index("bone")
                group = c.i8()
                mask = c.u16()
                shape = c.i8()
                size = c.vec3()
                position = c.vec3()
                rotation = c.vec3()
                mass, move_d, rot_d, repulsion, friction = c.unpack(struct.Struct("<5f"))
                mode = c.i8()
                pf.rigid_bodies.append(RigidBody(name, name_e, bone, group, mask, shape, size, position, rotation,
                                                 mass, move_d, rot_d, repulsion, friction, mode))
            c.where = T("joint")
            n = c.count(T("joint"), 8 + 1 + 2 * h.rigid_index_size + 96)
            for i in range(n):
                c.where = T("joint[%d]") % i
                name = self.text()
                name_e = self.text()
                kind = c.i8()
                rigid_a = self.index("rigid")
                rigid_b = self.index("rigid")
                vecs = [c.vec3() for _ in range(8)]
                pf.joints.append(Joint(name, name_e, kind, rigid_a, rigid_b, *vecs))
            if h.version >= 2.05:
                c.where = T("soft body")
                n = c.count(T("soft body"), 8 + 1 + h.material_index_size + 1 + 2 + 1 + 8 + 8 + 4 + 12 * 4 + 6 * 4 + 16 + 12 + 8)
                for i in range(n):
                    c.where = T("soft body[%d]") % i
                    pf.soft_bodies.append(self._read_soft_body())
        except PmxFormatError as exc:
            self.warn(T("file tail"), T("%s. Stopped reading here; the remaining rigid bodies, joints and soft bodies were skipped.") % exc)
            c.pos = c.size

    def _read_soft_body(self) -> SoftBody:
        c = self.cur
        h = self.hdr
        sb = SoftBody()
        sb.name = self.text()
        sb.name_e = self.text()
        sb.shape = c.i8()
        sb.material = self.index("material")
        sb.group = c.i8()
        sb.no_collision_mask = c.u16()
        sb.flags = c.u8()
        sb.blink_distance = c.i32()
        sb.cluster_count = c.i32()
        sb.total_mass = c.f32()
        sb.collision_margin = c.f32()
        sb.aero_model = c.i32()
        sb.config = c.unpack(struct.Struct("<12f"))
        sb.cluster = c.unpack(struct.Struct("<6f"))
        sb.iteration = c.unpack(struct.Struct("<4i"))
        sb.material_params = c.unpack(struct.Struct("<3f"))
        anchors = c.count(T("soft body anchor"), h.rigid_index_size + h.vertex_index_size + 1)
        for _ in range(anchors):
            rigid = self.index("rigid")
            vertex = self.index("vertex", signed=False)
            near = c.u8()
            sb.anchors.append((rigid, vertex, near))
        pins = c.count(T("soft body pinned vertex"), h.vertex_index_size)
        for _ in range(pins):
            sb.pin_vertices.append(self.index("vertex", signed=False))
        return sb

    def parse(self) -> PmxFile:
        c = self.cur
        self.read_header()
        self.read_names()
        self.read_vertices()
        self.read_faces()
        self.read_textures()
        self.read_materials()
        self.read_bones()
        self.read_morphs()
        self.read_display_frames()
        self.read_physics()
        c.where = T("end of file")
        self.pf.trailing_bytes = c.remaining()
        _post_check(self.pf, self.warns)
        self.pf.warnings = self.warns.result()
        return self.pf


# ---------------------------------------------------------------------------
# 読めたあとの整合性チェック（警告として PmxFile.warnings に入る）
# ---------------------------------------------------------------------------

def _post_check(pf: PmxFile, w: _Sink) -> None:
    h = pf.header
    n_vertices = len(pf.positions)
    n_tex, n_mat, n_bone, n_morph = len(pf.textures), len(pf.materials), len(pf.bones), len(pf.morphs)
    n_rigid = len(pf.rigid_bodies)

    if h.signature != b"PMX ":
        w.add(T("header"), T('The signature is not "PMX " (%r).') % (h.signature,))
    if h.global_count != 8:
        w.add(T("header"), T("The global settings size is not 8 bytes (%d).") % h.global_count)
    for label, size, count, signed in (
            (T("vertex"), h.vertex_index_size, n_vertices, False), (T("texture"), h.texture_index_size, n_tex, True),
            (T("material"), h.material_index_size, n_mat, True), (T("bone"), h.bone_index_size, n_bone, True),
            (T("morph"), h.morph_index_size, n_morph, True), (T("rigid body"), h.rigid_index_size, n_rigid, True)):
        capacity = 1 << (8 * size - (1 if signed else 0))
        if count > capacity:
            w.add(T("header"), T("The %s index size of %d bytes cannot address %d items.") % (label, size, count))

    if pf.trailing_bytes:
        w.add(T("file tail"), T("There are %d unread bytes left at the end of the file.") % pf.trailing_bytes)

    # 頂点
    if n_vertices:
        for label, arr in ((T("vertex position"), pf.positions), (T("vertex normal"), pf.normals), ("UV", pf.uvs), (T("edge scale"), pf.edge_scales.reshape(-1, 1))):
            ok = np.isfinite(arr).all(axis=1)
            if not ok.all():
                w.add(T("vertex"), T("NaN/Inf in %s: %d vertices (first: vertex %d).") % (label, int((~ok).sum()), int(np.argmin(ok))))
        if pf.extra_uvs is not None and not np.isfinite(pf.extra_uvs).all():
            w.add(T("vertex"), T("Additional UVs contain NaN/Inf."))
        types = pf.weight_types
        if h.version < 2.05 and (types == 4).any():
            w.add(T("vertex"), T("The file is PMX 2.0 but has %d QDEF vertices.") % int((types == 4).sum()))
        wb = pf.weight_bones
        used = np.zeros(wb.shape, dtype=bool)
        used[types == 0, 0] = True
        used[(types == 1) | (types == 3), :2] = True
        used[(types == 2) | (types == 4)] = True
        ww = pf.weights
        # BDEF4/QDEF で重みが 0 の枠は未使用扱い（ボーン番号が -1 のことがある）
        quad = (types == 2) | (types == 4)
        used[quad] &= ww[quad] != 0
        bad = used & ((wb < 0) | (wb >= n_bone))
        if bad.any():
            rows = np.nonzero(bad.any(axis=1))[0]
            w.add(T("vertex"), T("Vertex bone indices are out of range for %d bones (%d vertices, first: vertex %d).") % (n_bone, rows.size, int(rows[0])))
        if not np.isfinite(ww).all() or (ww < -1e-6).any() or (ww > 1 + 1e-6).any():
            w.add(T("vertex"), T("Some vertex weights are not finite values from 0 to 1."))
        else:
            total = ww.sum(axis=1)
            off = np.abs(total - 1.0) > 0.01
            if off.any():
                w.add(T("vertex"), T("Vertices whose weights do not sum to 1: %d (first: vertex %d).") % (int(off.sum()), int(np.argmax(off))))

    # 面
    faces = pf.faces
    if len(faces):
        lo, hi = int(faces.min()), int(faces.max())
        if hi >= n_vertices:
            bad = (faces >= n_vertices).any(axis=1)
            w.add(T("face"), T("Face vertex indices are out of range for %d vertices (max %d, %d faces, first: face %d).") % (n_vertices, hi, int(bad.sum()), int(np.argmax(bad))))

    # 材質
    total_faces = sum(m.face_count for m in pf.materials)
    if total_faces != len(faces) or sum(m.index_count for m in pf.materials) != len(faces) * 3:
        w.add(T("material"), T("The total face index count of the materials (%d) does not match the face index count (%d).") % (sum(m.index_count for m in pf.materials), len(faces) * 3))
    for i, m in enumerate(pf.materials):
        for label, v in ((T("texture"), m.texture), (T("sphere"), m.sphere)):
            if v < -1 or v >= n_tex:
                w.add(T("material"), T("material[%d] %r: %s index %d is out of range (%d textures).") % (i, m.name, label, v, n_tex))
        if m.sphere_mode not in (0, 1, 2, 3):
            w.add(T("material"), T("material[%d] %r: sphere mode %d should be 0 to 3.") % (i, m.name, m.sphere_mode))
        if m.toon_shared:
            if not 0 <= m.toon <= 9:
                w.add(T("material"), T('material[%d] %r: shared toon index %d should be 0 to 9.') % (i, m.name, m.toon))
        elif m.toon < -1 or m.toon >= n_tex:
            w.add(T("material"), T("material[%d] %r: toon texture index %d is out of range (%d textures).") % (i, m.name, m.toon, n_tex))
        if h.version < 2.05 and m.flags & 0xE0:
            w.add(T("material"), T("material[%d] %r has draw flags 0x%02X that are undefined in PMX 2.0.") % (i, m.name, m.flags & 0xE0))
        if m.flags & ~0xFF:
            w.add(T("material"), T("material[%d] %r: draw flags 0x%X exceed 1 byte.") % (i, m.name, m.flags))

    # ボーン
    for i, b in enumerate(pf.bones):
        label = T("bone[%d] %r") % (i, b.name)
        if b.parent < -1 or b.parent >= n_bone or b.parent == i:
            w.add(T("bone"), T("%s: parent %d is out of range (%d bones) or is the bone itself.") % (label, b.parent, n_bone))
        if b.connect_by_bone and (b.tail_bone < -1 or b.tail_bone >= n_bone):
            w.add(T("bone"), T("%s: tail bone %d is out of range.") % (label, b.tail_bone))
        if (b.grant_rotate or b.grant_move) and (b.grant_parent < 0 or b.grant_parent >= n_bone):
            w.add(T("bone"), T("%s: append parent %d is out of range.") % (label, b.grant_parent))
        if b.is_ik:
            if b.ik_target < 0 or b.ik_target >= n_bone:
                w.add(T("bone"), T("%s: IK target %d is out of range.") % (label, b.ik_target))
            for link in b.ik_links:
                if link.bone < 0 or link.bone >= n_bone:
                    w.add(T("bone"), T("%s: IK link bone %d is out of range.") % (label, link.bone))
        if not all(math.isfinite(v) for v in b.position):
            w.add(T("bone"), T("%s: the position is not a finite number.") % label)
    parents = [b.parent if -1 <= b.parent < n_bone and b.parent != i else -1 for i, b in enumerate(pf.bones)]
    state = [0] * n_bone
    for start in range(n_bone):
        if state[start]:
            continue
        path = []
        cur = start
        while cur != -1 and state[cur] == 0:
            state[cur] = 1
            path.append(cur)
            cur = parents[cur]
        if cur != -1 and state[cur] == 1:
            w.add(T("bone"), T("The bone hierarchy has a loop (including bone[%d] %r).") % (cur, pf.bones[cur].name))
        for p in path:
            state[p] = 2

    # モーフ
    for i, mo in enumerate(pf.morphs):
        label = T("morph[%d] %r") % (i, mo.name)
        if not 0 <= mo.panel <= 4:
            w.add(T("morph"), T("%s: panel %d should be 0 to 4.") % (label, mo.panel))
        if mo.kind == 8:
            for o in mo.offsets:
                if o.material < -1 or o.material >= n_mat:
                    w.add(T("morph"), T("%s: material index %d is out of range (%d materials).") % (label, o.material, n_mat))
                    break
                if o.operation not in (0, 1):
                    w.add(T("morph"), T("%s: operation type %d should be 0 or 1.") % (label, o.operation))
                    break
        elif mo.data is not None and mo.count:
            d = mo.data
            if mo.kind in (1,) or 3 <= mo.kind <= 7:
                if int(d["index"].max()) >= n_vertices:
                    w.add(T("morph"), T("%s: vertex indices are out of range (%d vertices).") % (label, n_vertices))
            elif mo.kind == 2:
                if int(d["bone"].min()) < 0 or int(d["bone"].max()) >= n_bone:
                    w.add(T("morph"), T("%s: bone indices are out of range (%d bones).") % (label, n_bone))
            elif mo.kind in (0, 9):
                if int(d["index"].min()) < 0 or int(d["index"].max()) >= n_morph:
                    w.add(T("morph"), T("%s: morph indices are out of range (%d morphs).") % (label, n_morph))
                if (d["index"] == i).any():
                    w.add(T("morph"), T("%s refers to itself.") % label)
            elif mo.kind == 10:
                if int(d["rigid"].min()) < 0 or int(d["rigid"].max()) >= n_rigid:
                    w.add(T("morph"), T("%s: rigid body indices are out of range (%d rigid bodies).") % (label, n_rigid))

    # 表示枠
    for i, fr in enumerate(pf.display_frames):
        for kind, idx in fr.items:
            limit = n_bone if kind == 0 else n_morph
            if idx < 0 or idx >= limit:
                w.add(T("display frame"), T("display frame[%d] %r: %s index %d is out of range (count: %d).") % (i, fr.name, T("bone") if kind == 0 else T("morph"), idx, limit))

    # 剛体・ジョイント
    for i, r in enumerate(pf.rigid_bodies):
        if r.bone < -1 or r.bone >= n_bone:
            w.add(T("rigid body"), T("rigid body[%d] %r: bone index %d is out of range.") % (i, r.name, r.bone))
        if r.shape not in (0, 1, 2):
            w.add(T("rigid body"), T("rigid body[%d] %r: shape %d should be 0 to 2.") % (i, r.name, r.shape))
        if r.mode not in (0, 1, 2):
            w.add(T("rigid body"), T("rigid body[%d] %r: physics mode %d should be 0 to 2.") % (i, r.name, r.mode))
    max_joint_kind = 5 if h.version >= 2.05 else 0
    for i, j in enumerate(pf.joints):
        for label, v in (("A", j.rigid_a), ("B", j.rigid_b)):
            if v < -1 or v >= n_rigid:
                w.add(T("joint"), T("joint[%d] %r: rigid body %s %d is out of range.") % (i, j.name, label, v))
        if not 0 <= j.kind <= max_joint_kind:
            w.add(T("joint"), T("joint[%d] %r: type %d should be 0 to %d.") % (i, j.name, j.kind, max_joint_kind))
    for i, s in enumerate(pf.soft_bodies):
        if s.material < -1 or s.material >= n_mat:
            w.add(T("soft body"), T("soft body[%d] %r: material index %d is out of range.") % (i, s.name, s.material))


# ---------------------------------------------------------------------------
# 公開関数
# ---------------------------------------------------------------------------

def load(path) -> PmxFile:
    """PMX 2.0 / 2.1 を読んで PmxFile（PmxModel を継承）を返す。

    壊れていて最後まで読めないときは PmxFormatError。読めたが仕様と合わない点は
    PmxFile.warnings に入る（剛体以降が途中で切れているときも、読めた分は返す）。
    """
    path = os.fspath(path)
    with open(path, "rb") as fh:
        buf = fh.read()
    return _Parser(buf, path).parse()


def load_bytes(data: bytes, path: str = "") -> PmxFile:
    """メモリ上の PMX を読む（テスト用）。"""
    return _Parser(bytes(data), path).parse()


def texture_file(pmx_path, texture_path: str) -> str:
    """PMX に書かれたテクスチャパス（"\\" 区切り）を、PMX を基準にした実ファイルのパスにする。"""
    rel = texture_path.replace("\\", os.sep)
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(os.fspath(pmx_path))), rel))


def validate(path, *, stage2pmx: bool = True, check_textures: bool = True) -> List[str]:
    """PMX を厳密に検査して、見つかった問題の一覧を返す（問題が無ければ空のリスト）。

    stage2pmx=False: PMX として正しいか（構造・番号の範囲・フラグ・ファイル末尾の余りなど）。
    stage2pmx=True : さらに、このツールが出す PMX の約束（2.0・UTF-16LE・追加UV 0・全頂点 BDEF1、
                     表示枠 Root/表情、ボーン名・モーフ名が一意で cp932 15 バイト以内、
                     全ボーン・全モーフが表示枠に登録済み、剛体・ジョイントなし、
                     テクスチャのパスが相対・"\\" 区切り）も確認する。
    check_textures=True: テクスチャのファイルが PMX の隣に実在し、空でないことを確認する。
    """
    path = os.fspath(path)
    try:
        pf = load(path)
    except PmxFormatError as exc:
        return [T("Cannot read as PMX: %s") % exc]
    except OSError as exc:
        return [T("Cannot open the file: %s") % exc]
    problems = list(pf.warnings)
    h = pf.header
    if abs(h.version - 2.0) > 1e-4 and abs(h.version - 2.1) > 1e-4:
        problems.append(T("PMX version %s is not 2.0/2.1.") % h.version)

    if stage2pmx:
        problems += _check_stage2pmx(pf)
    if check_textures:
        problems += _check_texture_files(pf, path, stage2pmx)
    return problems


def _check_stage2pmx(pf: PmxFile) -> List[str]:
    w = _Sink()
    h = pf.header
    if abs(h.version - 2.0) > 1e-4:
        w.add(T("header"), T("The PMX version is not 2.0 (%s).") % h.version)
    if h.encoding != 0:
        w.add(T("header"), T("The text encoding is not UTF-16LE (value %d).") % h.encoding)
    if h.additional_uv != 0:
        w.add(T("header"), T("The additional UV count is not 0 (%d).") % h.additional_uv)
    if len(pf.positions):
        if (pf.weight_types != 0).any():
            w.add(T("vertex"), T("Vertices that are not BDEF1: %d.") % int((pf.weight_types != 0).sum()))
        if len(pf.bones) == 0:
            w.add(T("bone"), T("There are vertices but no bones."))
    if pf.bones and pf.bones[0].parent != -1:
        w.add(T("bone"), T("bone[0] has a parent (the root bone '全ての親' should have none)."))  # noqa: i18n
    if pf.rigid_bodies or pf.joints or pf.soft_bodies:
        w.add(T("physics"), T("Found %d rigid bodies, %d joints and %d soft bodies (this tool should not output any).")
              % (len(pf.rigid_bodies), len(pf.joints), len(pf.soft_bodies)))

    for kind, items in ((T("bone"), pf.bones), (T("morph"), pf.morphs)):
        seen: Dict[bytes, int] = {}
        for i, item in enumerate(items):
            label = "%s[%d] %r" % (kind, i, item.name)
            if item.name == "":
                w.add(kind, T("%s: the name is empty.") % label)
                continue
            encoded = item.name.encode("cp932", errors="replace")
            if len(encoded) > 15:
                w.add(kind, T("%s: the name is %d bytes in cp932 (15 bytes max).") % (label, len(encoded)))
            if encoded in seen:
                w.add(kind, T("%s: the name duplicates %s[%d] (compared as cp932).") % (label, kind, seen[encoded]))
            seen.setdefault(encoded, i)
    for i, mo in enumerate(pf.morphs):
        if mo.kind != 8:
            w.add(T("morph"), T("morph[%d] %r is not a material morph (type %d).") % (i, mo.name, mo.kind))

    frames = pf.display_frames
    if len(frames) < 2 or frames[0].name != "Root" or not frames[0].special \
            or frames[1].name != "表情" or not frames[1].special:  # noqa: i18n
        w.add(T("display frame"), T('The first two display frames are not the special Root frame and facial expression frame.'))
    else:
        if pf.bones and (0, 0) not in frames[0].items:
            w.add(T("display frame"), T("Display frame Root does not contain bone 0."))
    registered_bones = {idx for fr in frames for kind, idx in fr.items if kind == 0}
    registered_morphs = {idx for fr in frames for kind, idx in fr.items if kind == 1}
    for i, b in enumerate(pf.bones):
        if i not in registered_bones:
            w.add(T("display frame"), T("bone[%d] %r is not in any display frame (it cannot be moved in MMD).") % (i, b.name))
    for i, mo in enumerate(pf.morphs):
        if i not in registered_morphs:
            w.add(T("display frame"), T("morph[%d] %r is not in any display frame (it cannot be used in MMD).") % (i, mo.name))
    for i, fr in enumerate(frames):
        if i >= 2 and fr.special:
            w.add(T("display frame"), T("display frame[%d] %r is special (only the first two should be special).") % (i, fr.name))

    for i, path in enumerate(pf.textures):
        label = T("texture[%d] %r") % (i, path)
        if "/" in path:
            w.add(T("texture"), T("%s: the path contains '/' (the separator must be '\\').") % label)
        if path.startswith("\\") or (len(path) > 1 and path[1] == ":"):
            w.add(T("texture"), T("%s is an absolute path.") % label)
        if ".." in path.split("\\"):
            w.add(T("texture"), T("%s points to a parent folder (..).") % label)
        if path == "":
            w.add(T("texture"), T("%s: the path is empty.") % label)
    return w.result()


def _check_texture_files(pf: PmxFile, pmx_path: str, stage2pmx: bool) -> List[str]:
    w = _Sink()
    for i, tex in enumerate(pf.textures):
        if tex == "":
            continue
        real = texture_file(pmx_path, tex)
        try:
            found = os.path.isfile(real)
            empty = found and os.path.getsize(real) == 0
        except (ValueError, OSError):
            found, empty = False, False
        if not found:
            w.add(T("texture"), T("texture[%d] %r: file not found (%s).") % (i, tex, real))
        elif empty:
            w.add(T("texture"), T("texture[%d] %r: the file is empty.") % (i, tex))
    return w.result()


def summarize(pf: PmxFile) -> Dict[str, Any]:
    """読み込み結果の件数まとめ（レポート・デバッグ用）。"""
    kinds: Dict[str, int] = {}
    for m in pf.morphs:
        key = T(_MORPH_KIND_NAMES.get(getattr(m, "kind", 8), "?"))
        kinds[key] = kinds.get(key, 0) + 1
    return {
        "version": pf.header.version,
        "vertices": len(pf.positions),
        "faces": len(pf.faces),
        "textures": len(pf.textures),
        "materials": len(pf.materials),
        "bones": len(pf.bones),
        "morphs": len(pf.morphs),
        "morph_kinds": kinds,
        "display_frames": len(pf.display_frames),
        "rigid_bodies": len(pf.rigid_bodies),
        "joints": len(pf.joints),
        "soft_bodies": len(pf.soft_bodies),
        "weight_types": {int(t): int((pf.weight_types == t).sum()) for t in np.unique(pf.weight_types)},
        "additional_uv": pf.header.additional_uv,
        "trailing_bytes": pf.trailing_bytes,
    }


if __name__ == "__main__":      # 例: python3 pmx_reader.py model.pmx
    import json
    import sys

    if len(sys.argv) < 2:
        print(T("Usage: pmx_reader.py <PMX file> [--generic]"))
        raise SystemExit(2)
    target = sys.argv[1]
    generic = "--generic" in sys.argv[2:]
    loaded = load(target)
    print(json.dumps(summarize(loaded), ensure_ascii=False, indent=2))
    found = validate(target, stage2pmx=not generic)
    print(T("Problems: %d") % len(found))
    for line in found:
        print(" -", line)
    raise SystemExit(1 if found else 0)
