# PmxModel -> PMX 2.0 ファイル（MMD Tools に依存しない独立実装）
#
# 役割:
#   build 側が「PMX にそのまま書く値」まで整えた PmxModel を受け取り、
#   値を変えずに PMX 2.0 のバイナリに並べる。座標変換・UV反転・面の向きは行わない。
#
# 書き出す PMX の仕様（MMD で確実に読めるようにするための固定値）:
#   - バージョン 2.0 / 文字コード UTF-16LE / 追加UV 0 / 全頂点 BDEF1
#   - インデックスのサイズは要素数から 1/2/4 バイトを選ぶ（頂点は符号なし、
#     テクスチャ・材質・ボーン・モーフ・剛体は符号付き）。
#     選び方は MMD Tools と同じ基準で、最大値より 1 つ余裕を見る
#     （符号なし 1 バイトは 255 個まで、2 バイトは 65535 個まで。
#       符号付き 1 バイトは 127 個まで、2 バイトは 32767 個まで）。
#   - 剛体・ジョイントは 0 個
#
# 書く前に model を検査し、矛盾があればメッセージ(言語は i18n.py の設定)付きの ValueError を出す。
# 検査だけを行う check_model() も公開している。
#
# 公開するもの:
#   save(path, model, strict=False) -> SaveInfo   PMX を書く（失敗時は何も残さない）
#   to_bytes(model) -> bytes                      メモリ上に PMX を作る（テスト用）
#   check_model(model) -> (errors, warnings)      検査だけ行う
#   index_size(count, signed) -> int              インデックスのバイト数
#   NameAllocator / sanitize_mmd_name             ボーン名・モーフ名を MMD 用に整える
#   mmd_name_bytes(name) -> bytes                 VMD に書かれる形（cp932）のバイト列
#
# このファイルは numpy と i18n.py だけに依存する（bpy は使わない）。Python 3.9 以上で動く。

from __future__ import annotations

import math
import os
import re
import struct
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .i18n import T

PMX_SIGNATURE = b"PMX "
PMX_VERSION = 2.0
ENCODING_UTF16LE = 0
MMD_NAME_LIMIT = 15          # VMD のボーン名・モーフ名欄のバイト数（cp932）
SHARED_TOON_MAX = 9          # 共有トゥーン toon01〜toon10 は 0〜9
FLOAT32_MAX = 3.4028234663852886e38

_SIGNED_DTYPE = {1: np.dtype("i1"), 2: np.dtype("<i2"), 4: np.dtype("<i4")}
_UNSIGNED_DTYPE = {1: np.dtype("u1"), 2: np.dtype("<u2"), 4: np.dtype("<u4")}
_SIGNED_FMT = {1: "<b", 2: "<h", 4: "<i"}


# ---------------------------------------------------------------------------
# 小さな道具
# ---------------------------------------------------------------------------

def index_size(count: int, signed: bool) -> int:
    """要素数 count の配列を指すインデックスのバイト数（1/2/4）。

    最大値ちょうどまでは使わず 1 つ余裕を見る（0xFF などが「無し」の値と
    紛れるのを避けるため。MMD Tools と同じ基準）。
    """
    limit_per_byte = 2 if signed else 1
    if (1 << 8) // limit_per_byte > count:
        return 1
    if (1 << 16) // limit_per_byte > count:
        return 2
    return 4


def mmd_name_bytes(name: str) -> bytes:
    """VMD の名前欄に入る形（cp932。変換できない文字は '?' になる）。"""
    return name.encode("cp932", errors="replace")


def _cp932_ok(text: str) -> bool:
    try:
        text.encode("cp932")
        return True
    except UnicodeEncodeError:
        return False


def _pack_text(text: str) -> bytes:
    data = text.encode("utf-16-le")
    return struct.pack("<i", len(data)) + data


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


# ---------------------------------------------------------------------------
# ボーン名・モーフ名を MMD 用に整える
# ---------------------------------------------------------------------------

def sanitize_mmd_name(name: str, max_bytes: int = MMD_NAME_LIMIT, fallback: str = "名前") -> str:  # noqa: i18n
    """cp932 にできない文字・制御文字を '_' に置き換え、max_bytes バイト以内に切り詰める。

    重複の回避は行わない（重複を避けたいときは NameAllocator を使う）。
    """
    chars: List[str] = []
    for ch in str(name):
        if ord(ch) < 32 or ord(ch) == 127 or not _cp932_ok(ch):
            ch = "_"
        chars.append(ch)
    text = "".join(chars).strip()
    out: List[str] = []
    used = 0
    for ch in text:
        size = len(ch.encode("cp932"))
        if used + size > max_bytes:
            break
        out.append(ch)
        used += size
    result = "".join(out).strip()
    if not result:
        result = fallback if len(fallback.encode("cp932", errors="replace")) <= max_bytes else "_"
    return result


class NameAllocator:
    """重複しない MMD 用の名前（cp932 で max_bytes バイト以内）を順に払い出す。

    同じ名前が来たら末尾に "~2", "~3" ... を付ける（付けた分だけ元の名前を削る）。
    ボーン用とモーフ用で別々のインスタンスを使うこと（MMD では別の名前空間）。
    """

    def __init__(self, max_bytes: int = MMD_NAME_LIMIT, used: Iterable[str] = ()):
        self.max_bytes = max_bytes
        self._used = set()
        for name in used:
            self._used.add(mmd_name_bytes(name))

    def alloc(self, name: str, fallback: str = "名前") -> str:  # noqa: i18n
        base = sanitize_mmd_name(name, self.max_bytes, fallback)
        candidate = base
        n = 1
        while mmd_name_bytes(candidate) in self._used:
            n += 1
            suffix = "~%d" % n
            room = self.max_bytes - len(suffix)
            candidate = sanitize_mmd_name(base, room, fallback) + suffix
        self._used.add(mmd_name_bytes(candidate))
        return candidate


# ---------------------------------------------------------------------------
# 検査
# ---------------------------------------------------------------------------

class _Sink:
    """同じ種類のメッセージが大量に出ても読めるよう、種類ごとに件数を絞って集める。"""

    CAP = 8

    def __init__(self) -> None:
        self._items: List[Tuple[str, str]] = []
        self._count: Dict[str, int] = {}

    def add(self, kind: str, text: str) -> None:
        n = self._count.get(kind, 0) + 1
        self._count[kind] = n
        if n <= self.CAP:
            self._items.append((kind, text))

    def result(self) -> List[str]:
        out = [text for _, text in self._items]
        for kind, n in self._count.items():
            if n > self.CAP:
                out.append(T("(%s: %d more not shown)") % (T(kind), n - self.CAP))
        return out

    def __bool__(self) -> bool:
        return bool(self._items)


def _short(text: str, limit: int = 40) -> str:
    text = repr(text)
    return text if len(text) <= limit else text[: limit - 1] + "…'"


def _float_tuple(value, count: int):
    """長さ count の有限な数値の並びなら float のタプルを返す。駄目なら None。"""
    try:
        seq = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return None
    if len(seq) != count:
        return None
    for v in seq:
        if not math.isfinite(v) or abs(v) > FLOAT32_MAX:
            return None
    return seq


def _float_scalar(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or abs(v) > FLOAT32_MAX:
        return None
    return v


_ABSOLUTE_WIN = re.compile(r"^[A-Za-z]:")
_WIN_BAD_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]')


@dataclass
class _Prepared:
    """検査を通ったあとの、書き出しに使う配列たち。"""

    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    bone_indices: np.ndarray
    faces: np.ndarray


def _float_matrix(value, cols: int, label: str, sink: _Sink, n_expected: Optional[int]):
    if value is None:
        return None
    try:
        arr = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        sink.add("array", T("Cannot convert %s to a numeric array.") % label)
        return None
    if arr.size == 0 and arr.ndim != 2:
        arr = arr.reshape(0, cols)
    if arr.ndim != 2 or arr.shape[1] != cols:
        sink.add("array", T("%s does not have the shape (vertex count, %d) (actual: %s).") % (label, cols, tuple(arr.shape)))
        return None
    if n_expected is not None and arr.shape[0] != n_expected:
        sink.add("array", T("%s: row count %d does not match vertex count %d.") % (label, arr.shape[0], n_expected))
        return None
    return arr


def _inspect(model) -> Tuple[Optional[_Prepared], List[str], List[str]]:
    """model を検査する。(書き出し用配列, エラー一覧, 警告一覧) を返す。"""
    err = _Sink()
    warn = _Sink()

    # ----- 頂点 -----
    positions = _float_matrix(getattr(model, "positions", None), 3, T("vertex positions"), err, None)
    n = 0 if positions is None else int(positions.shape[0])
    normals = _float_matrix(getattr(model, "normals", None), 3, T("vertex normals"), err, n)
    uvs = _float_matrix(getattr(model, "uvs", None), 2, "UV uvs", err, n)
    if n > 0:
        if getattr(model, "normals", None) is None:
            err.add("array", T("The 'normals' array is missing (there are %d vertices).") % n)
        if getattr(model, "uvs", None) is None:
            err.add("array", T("The 'uvs' array is missing (there are %d vertices).") % n)
    if n == 0:
        positions = np.zeros((0, 3), np.float32)
        normals = np.zeros((0, 3), np.float32) if normals is None else normals
        uvs = np.zeros((0, 2), np.float32) if uvs is None else uvs

    for label, arr in ((T("position data"), positions), (T("normal data"), normals), ("UV", uvs)):
        if arr is None or arr.size == 0:
            continue
        ok_rows = np.isfinite(arr).all(axis=1)
        if not ok_rows.all():
            bad = int((~ok_rows).sum())
            first = int(np.argmin(ok_rows))
            err.add("non-finite value", T("NaN/Inf found in %s at %d vertices (first: vertex %d). MMD will not be able to read the file.") % (label, bad, first))

    if normals is not None and normals.size and np.isfinite(normals).all():
        sq = np.einsum("ij,ij->i", normals, normals)
        off = np.abs(sq - 1.0) > 0.02
        if off.any():
            warn.add("normal", T("%d vertices have a normal whose length is not 1 (first: vertex %d).") % (int(off.sum()), int(np.argmax(off))))

    # 頂点のボーン番号（None のときは全頂点をボーン0に付ける）
    nb = len(getattr(model, "bones", []) or [])
    bone_indices = getattr(model, "bone_indices", None)
    if bone_indices is None:
        bone_arr = np.zeros(n, dtype=np.int32)
    else:
        raw = np.asarray(bone_indices)
        if raw.size == 0 and raw.ndim != 1:
            raw = raw.reshape(0)
        if raw.dtype.kind not in "iu":
            err.add("array", T("Vertex bone_indices is not an integer array (dtype=%s).") % raw.dtype)
            bone_arr = np.zeros(n, dtype=np.int32)
        elif raw.ndim != 1 or raw.shape[0] != n:
            err.add("array", T("Vertex bone_indices does not have the shape (vertex count %d,) (actual: %s).") % (n, tuple(raw.shape)))
            bone_arr = np.zeros(n, dtype=np.int32)
        else:
            bone_arr = raw.astype(np.int64, copy=False)
    if n > 0:
        if nb == 0:
            err.add("bone", T("There are no bones, so vertices cannot be weighted (BDEF1)."))
        elif bone_arr.size:
            lo, hi = int(bone_arr.min()), int(bone_arr.max())
            if lo < 0 or hi >= nb:
                err.add("bone", T("Vertex bone index is out of range (min %d, max %d, bone count %d).") % (lo, hi, nb))

    edge_scale = _float_scalar(getattr(model, "edge_scale", 1.0))
    if edge_scale is None:
        err.add("value", T("Vertex edge_scale is not a finite number."))

    # ----- 面 -----
    faces_raw = getattr(model, "faces", None)
    if faces_raw is None:
        faces = np.zeros((0, 3), dtype=np.int64)
    else:
        faces = np.asarray(faces_raw)
        if faces.size == 0:
            faces = faces.reshape(0, 3).astype(np.int64)
        elif faces.dtype.kind not in "iu":
            err.add("array", T("faces is not an integer array (dtype=%s).") % faces.dtype)
            faces = np.zeros((0, 3), dtype=np.int64)
        elif faces.ndim != 2 or faces.shape[1] != 3:
            err.add("array", T("faces does not have the shape (triangle count, 3) (actual: %s).") % (tuple(faces.shape),))
            faces = np.zeros((0, 3), dtype=np.int64)
    m = int(faces.shape[0])

    materials = list(getattr(model, "materials", []) or [])
    counts: List[int] = []
    for i, mat in enumerate(materials):
        fc = getattr(mat, "face_count", None)
        if not _is_int(fc) or fc < 0:
            err.add("material", T("Material[%d] %s: face_count is not an integer of 0 or more (%r).") % (i, _short(getattr(mat, "name", "")), fc))
            counts.append(0)
        else:
            counts.append(int(fc))

    if m:
        fmin, fmax = int(faces.min()), int(faces.max())
        if fmin < 0 or fmax >= n:
            bad_rows = (faces < 0).any(axis=1) | (faces >= n).any(axis=1)
            first = int(np.argmax(bad_rows))
            owner = ""
            cum = 0
            for i, c in enumerate(counts):
                if first < cum + c:
                    owner = T("(a face of material[%d] %s)") % (i, _short(materials[i].name))
                    break
                cum += c
            err.add("face", T("Face vertex index is out of range (min %d, max %d, vertex count %d). Faces out of range: %d; first: face %d %s.")
                    % (fmin, fmax, n, int(bad_rows.sum()), first, owner))
        else:
            same = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
            if same.any():
                warn.add("face", T("%d faces repeat a vertex index (degenerate) (first: face %d).") % (int(same.sum()), int(np.argmax(same))))
            if n:
                used = np.zeros(n, dtype=bool)
                used[faces.reshape(-1)] = True
                unused = int((~used).sum())
                if unused:
                    warn.add("vertex", T("%d vertices are not used by any face.") % unused)
    elif n:
        warn.add("vertex", T('There are %d vertices but no faces.') % n)

    if materials or m:
        if sum(counts) != m:
            err.add("material", T("The sum of material face_count (%d) does not match the number of faces (%d).") % (sum(counts), m))
    if m and not materials:
        err.add("material", T("There are %d faces but no materials.") % m)
    for i, c in enumerate(counts):
        if c == 0:
            warn.add("material", T("Material[%d] %s has 0 faces.") % (i, _short(materials[i].name)))

    # ----- テクスチャ -----
    textures = list(getattr(model, "textures", []) or [])
    nt = len(textures)
    seen_tex: Dict[str, int] = {}
    for i, path in enumerate(textures):
        if not isinstance(path, str):
            err.add("texture", T("Texture[%d]: path is not a string.") % i)
            continue
        if not path:
            warn.add("texture", T("Texture[%d]: path is empty.") % i)
            continue
        if "/" in path:
            err.add("texture", T("Texture[%d] %s: path contains '/'. PMX uses '\\' as the separator.") % (i, _short(path)))
        if path.startswith("\\") or _ABSOLUTE_WIN.match(path):
            err.add("texture", T("Texture[%d] %s is an absolute path. Use a path relative to the PMX file.") % (i, _short(path)))
        body = path[2:] if _ABSOLUTE_WIN.match(path) else path
        if _WIN_BAD_CHARS.search(body.replace("\\", "")):
            err.add("texture", T("Texture[%d] %s contains characters not allowed in Windows file names.") % (i, _short(path)))
        if ".." in path.split("\\"):
            warn.add("texture", T("Texture[%d] %s points to a parent folder (..). The link will break if the folder is moved.") % (i, _short(path)))
        if not _cp932_ok(path):
            warn.add("texture", T("Texture[%d] %s has characters that cp932 cannot represent; MMD on non-Japanese systems may fail to read it.") % (i, _short(path)))
        key = path.lower()
        if key in seen_tex:
            warn.add("texture", T("Texture[%d] has the same path as [%d]: %s.") % (i, seen_tex[key], _short(path)))
        else:
            seen_tex[key] = i

    # ----- 材質 -----
    referenced_tex = set()
    for i, mat in enumerate(materials):
        label = T("Material[%d] %s") % (i, _short(getattr(mat, "name", "")))
        if not isinstance(getattr(mat, "name", None), str):
            err.add("material", T("Material[%d]: name is not a string.") % i)
        for fname, cnt in (("diffuse", 4), ("specular", 3), ("ambient", 3), ("edge_color", 4)):
            if _float_tuple(getattr(mat, fname, None), cnt) is None:
                err.add("material", T("%s: %s is not %d finite numbers.") % (label, fname, cnt))
        for fname in ("shininess", "edge_size"):
            if _float_scalar(getattr(mat, fname, None)) is None:
                err.add("material", T("%s: %s is not a finite number.") % (label, fname))
        for fname in ("texture", "sphere"):
            v = getattr(mat, fname, -1)
            if not _is_int(v) or v < -1 or v >= nt:
                err.add("material", T("%s: %s index %r is out of range for texture count %d.") % (label, fname, v, nt))
            elif v >= 0:
                referenced_tex.add(int(v))
        mode = getattr(mat, "sphere_mode", 0)
        if not _is_int(mode) or not 0 <= mode <= 3:
            err.add("material", T("%s: sphere_mode %r must be one of 0-3.") % (label, mode))
        toon = getattr(mat, "toon", 0)
        if getattr(mat, "toon_shared", True):
            if not _is_int(toon) or not 0 <= toon <= SHARED_TOON_MAX:
                err.add("material", T("%s: shared toon index %r must be 0-%d.") % (label, toon, SHARED_TOON_MAX))
        else:
            if not _is_int(toon) or toon < -1 or toon >= nt:
                err.add("material", T("%s: toon texture index %r is out of range for texture count %d.") % (label, toon, nt))
            elif toon >= 0:
                referenced_tex.add(int(toon))
        if not isinstance(getattr(mat, "memo", ""), str):
            err.add("material", T("%s: memo is not a string.") % label)
    if materials:
        unused_tex = [i for i in range(nt) if i not in referenced_tex]
        if unused_tex:
            warn.add("texture", T("%d textures are not used by any material (e.g. [%d] %s).")
                     % (len(unused_tex), unused_tex[0], _short(str(textures[unused_tex[0]]))))

    # ----- ボーン -----
    bones = list(getattr(model, "bones", []) or [])
    parents: List[int] = []
    bone_names: Dict[bytes, int] = {}
    bone_name_raw: Dict[str, int] = {}
    for i, bone in enumerate(bones):
        label = T("Bone[%d] %s") % (i, _short(getattr(bone, "name", "")))
        name = getattr(bone, "name", None)
        if not isinstance(name, str):
            err.add("bone", T("Bone[%d]: name is not a string.") % i)
            name = ""
        _check_mmd_name("bone", label, name, i, bone_names, bone_name_raw, err, warn)
        if _float_tuple(getattr(bone, "position", None), 3) is None:
            err.add("bone", T("%s: position is not 3 finite numbers.") % label)
        if _float_tuple(getattr(bone, "tail_offset", None), 3) is None:
            err.add("bone", T("%s: tail_offset is not 3 finite numbers.") % label)
        layer = getattr(bone, "layer", 0)
        if not _is_int(layer) or not -(1 << 31) <= layer < (1 << 31):
            err.add("bone", T("%s: layer %r is not an integer.") % (label, layer))
        parent = getattr(bone, "parent", -1)
        if not _is_int(parent) or parent < -1 or parent >= nb or parent == i:
            err.add("bone", T("%s: parent %r is out of range for bone count %d, or is the bone itself.") % (label, parent, nb))
            parents.append(-1)
        else:
            parents.append(int(parent))
    if bones and parents[0] != -1:
        warn.add("bone", T("Bone[0] has a parent. Bone 0 should be the root bone '全ての親' (no parent)."))  # noqa: i18n
    _check_bone_cycles(parents, bones, err)

    # ----- モーフ -----
    morphs = list(getattr(model, "morphs", []) or [])
    nm = len(morphs)
    morph_names: Dict[bytes, int] = {}
    morph_name_raw: Dict[str, int] = {}
    for i, morph in enumerate(morphs):
        label = T("Morph[%d] %s") % (i, _short(getattr(morph, "name", "")))
        name = getattr(morph, "name", None)
        if not isinstance(name, str):
            err.add("morph", T("Morph[%d]: name is not a string.") % i)
            name = ""
        _check_mmd_name("morph", label, name, i, morph_names, morph_name_raw, err, warn)
        panel = getattr(morph, "panel", 4)
        if not _is_int(panel) or not 0 <= panel <= 4:
            err.add("morph", T("%s: panel %r must be one of 0-4 (1=eyebrow 2=eye 3=mouth 4=other).") % (label, panel))
        for j, off in enumerate(getattr(morph, "offsets", []) or []):
            olabel = T("%s offset[%d]") % (label, j)
            mi = getattr(off, "material", -1)
            if not _is_int(mi) or mi < -1 or mi >= len(materials):
                err.add("morph", T("%s: material index %r is out of range for material count %d.") % (olabel, mi, len(materials)))
            op = getattr(off, "operation", 0)
            if not _is_int(op) or op not in (0, 1):
                err.add("morph", T("%s: operation %r must be 0 (multiply) or 1 (add).") % (olabel, op))
            for fname, cnt in (("diffuse", 4), ("specular", 3), ("ambient", 3), ("edge_color", 4),
                               ("texture_factor", 4), ("sphere_factor", 4), ("toon_factor", 4)):
                if _float_tuple(getattr(off, fname, None), cnt) is None:
                    err.add("morph", T("%s: %s is not %d finite numbers.") % (olabel, fname, cnt))
            for fname in ("shininess", "edge_size"):
                if _float_scalar(getattr(off, fname, None)) is None:
                    err.add("morph", T("%s: %s is not a finite number.") % (olabel, fname))

    # ----- 表示枠 -----
    frames = list(getattr(model, "display_frames", []) or [])
    in_bone_frame = set()
    in_morph_frame = set()
    if len(frames) < 2:
        err.add("display frame", T("There are only %d display frames. [0]=Root and [1]=the facial expression frame are required.") % len(frames))
    else:
        if frames[0].name != "Root" or not frames[0].special:
            err.add("display frame", T("Display frame[0] must be \"Root\" with special=True (actual: %s, special=%s).") % (_short(frames[0].name), frames[0].special))
        if frames[1].name != "表情" or not frames[1].special:  # noqa: i18n
            err.add("display frame", T("Display frame[1] must be the facial expression frame with special=True (actual: %s, special=%s).") % (_short(frames[1].name), frames[1].special))
        if bones and (0, 0) not in [(int(t), int(i)) for t, i in frames[0].items if _is_int(t) and _is_int(i)]:
            err.add("display frame", T("Display frame Root does not contain bone 0 (the root bone '全ての親')."))  # noqa: i18n
    frame_names: Dict[str, int] = {}
    for i, frame in enumerate(frames):
        label = T("Display frame[%d] %s") % (i, _short(getattr(frame, "name", "")))
        if not isinstance(getattr(frame, "name", None), str):
            err.add("display frame", T("Display frame[%d]: name is not a string.") % i)
        if i >= 2 and getattr(frame, "special", False):
            err.add("display frame", T("%s has special=True. Only [0] Root and [1] the facial expression frame are special.") % label)
        if frame.name in frame_names:
            warn.add("display frame", T("%s has the same name as display frame[%d].") % (label, frame_names[frame.name]))
        else:
            frame_names[frame.name] = i
        for j, item in enumerate(getattr(frame, "items", []) or []):
            try:
                kind, idx = item
            except (TypeError, ValueError):
                err.add("display frame", T("%s: item[%d] is not in the form (type, index).") % (label, j))
                continue
            if kind == 0:
                if not _is_int(idx) or not 0 <= idx < nb:
                    err.add("display frame", T("%s: item[%d] bone index %r is out of range for bone count %d.") % (label, j, idx, nb))
                elif int(idx) in in_bone_frame:
                    warn.add("display frame", T("%s: bone[%d] is registered in more than one display frame (or twice in the same frame).") % (label, int(idx)))
                else:
                    in_bone_frame.add(int(idx))
            elif kind == 1:
                if not _is_int(idx) or not 0 <= idx < nm:
                    err.add("display frame", T("%s: item[%d] morph index %r is out of range for morph count %d.") % (label, j, idx, nm))
                elif int(idx) in in_morph_frame:
                    warn.add("display frame", T("%s: morph[%d] is registered in more than one display frame (or twice in the same frame).") % (label, int(idx)))
                else:
                    in_morph_frame.add(int(idx))
            else:
                err.add("display frame", T("%s: item[%d] type %r must be 0 (bone) or 1 (morph).") % (label, j, kind))
    for i in range(nb):
        if i not in in_bone_frame:
            warn.add("display frame", T("Bone[%d] %s is not in any display frame. It will not appear in MMD's bone selection and cannot be moved.") % (i, _short(bones[i].name)))
    for i in range(nm):
        if i not in in_morph_frame:
            warn.add("display frame", T("Morph[%d] %s is not in any display frame. It will not appear in MMD's 'Facial Manipulation' panel.") % (i, _short(morphs[i].name)))

    # ----- 文字列がエンコードできるか -----
    for label, text in ((T("Model name"), getattr(model, "name", "")), (T("English model name"), getattr(model, "name_e", "")),
                        (T("Comment"), getattr(model, "comment", "")), (T("English comment"), getattr(model, "comment_e", ""))):
        _check_text(label, text, err)
    for i, mat in enumerate(materials):
        _check_text(T("Name of material[%d]") % i, getattr(mat, "name", ""), err)
        _check_text(T("English name of material[%d]") % i, getattr(mat, "name_e", ""), err)
    for i, bone in enumerate(bones):
        _check_text(T("English name of bone[%d]") % i, getattr(bone, "name_e", ""), err)
    for i, morph in enumerate(morphs):
        _check_text(T("English name of morph[%d]") % i, getattr(morph, "name_e", ""), err)
    for i, frame in enumerate(frames):
        _check_text(T("Name of display frame[%d]") % i, getattr(frame, "name", ""), err)
        _check_text(T("English name of display frame[%d]") % i, getattr(frame, "name_e", ""), err)
    for i, path in enumerate(textures):
        if isinstance(path, str):
            _check_text(T("Path of texture[%d]") % i, path, err)

    errors = err.result()
    prepared = None
    if not errors:
        prepared = _Prepared(
            positions=np.ascontiguousarray(positions, dtype="<f4"),
            normals=np.ascontiguousarray(normals, dtype="<f4"),
            uvs=np.ascontiguousarray(uvs, dtype="<f4"),
            bone_indices=bone_arr,
            faces=faces,
        )
    return prepared, errors, warn.result()


def _check_text(label: str, text, sink: _Sink) -> None:
    if not isinstance(text, str):
        sink.add("string", T("%s is not a string.") % label)
        return
    try:
        text.encode("utf-16-le")
    except UnicodeEncodeError:
        sink.add("string", T("%s contains a character that cannot be encoded in UTF-16 (lone surrogate).") % label)


def _check_mmd_name(kind: str, label: str, name: str, index: int,
                    by_bytes: Dict[bytes, int], by_raw: Dict[str, int], err: _Sink, warn: _Sink) -> None:
    """ボーン名・モーフ名の規則（空でない・重複しない・cp932 で 15 バイト以内）。"""
    if name == "":
        err.add(kind, T("%s: name is empty.") % label)
        return
    encoded = mmd_name_bytes(name)
    if len(encoded) > MMD_NAME_LIMIT:
        err.add(kind, T("%s: name is %d bytes in cp932, over the %d-byte limit (it does not fit the name field of a VMD motion).")
                % (label, len(encoded), MMD_NAME_LIMIT))
    if not _cp932_ok(name):
        warn.add(kind, T("%s: name has characters that cp932 cannot represent; they become '?' in VMD.") % label)
    if name in by_raw:
        err.add(kind, T("The name of %s duplicates %s[%d].") % (label, T(kind), by_raw[name]))
    elif encoded in by_bytes:
        err.add(kind, T("The name of %s becomes identical to %s[%d] in cp932 (VMD cannot tell them apart).") % (label, T(kind), by_bytes[encoded]))
    by_raw.setdefault(name, index)
    by_bytes.setdefault(encoded, index)


def _check_bone_cycles(parents: Sequence[int], bones: Sequence, err: _Sink) -> None:
    state = [0] * len(parents)     # 0=未訪問 1=たどっている最中 2=確認済み
    for start in range(len(parents)):
        if state[start]:
            continue
        path: List[int] = []
        cur = start
        while cur != -1 and state[cur] == 0:
            state[cur] = 1
            path.append(cur)
            cur = parents[cur]
        if cur != -1 and state[cur] == 1:
            err.add("bone", T("Bone parenting forms a loop (includes bone[%d] %s).") % (cur, _short(bones[cur].name)))
        for p in path:
            state[p] = 2


def check_model(model) -> Tuple[List[str], List[str]]:
    """model を検査して (エラー一覧, 警告一覧) を返す。エラーがあると save() は書き出さない。

    警告は「書き出せるが MMD で困りやすい」もの（ボーン・モーフが表示枠に未登録、
    未使用の頂点・テクスチャ、cp932 に変換できない文字など）。
    """
    _, errors, warnings = _inspect(model)
    return errors, warnings


# ---------------------------------------------------------------------------
# バイナリ化
# ---------------------------------------------------------------------------

@dataclass
class SaveInfo:
    path: str
    size_bytes: int
    version: float
    vertex_count: int
    face_count: int
    material_count: int
    texture_count: int
    bone_count: int
    morph_count: int
    index_sizes: Dict[str, int]
    warnings: List[str] = field(default_factory=list)
    elapsed_sec: float = 0.0


def _index_sizes(model) -> Dict[str, int]:
    n_vertices = 0 if model.positions is None else len(model.positions)
    return {
        "vertex": index_size(n_vertices, False),
        "texture": index_size(len(model.textures), True),
        "material": index_size(len(model.materials), True),
        "bone": index_size(len(model.bones), True),
        "morph": index_size(len(model.morphs), True),
        "rigid": index_size(0, True),
    }


def _iter_chunks(model, prep: _Prepared, sizes: Dict[str, int]) -> Iterator[object]:
    sz_vertex, sz_tex, sz_mat = sizes["vertex"], sizes["texture"], sizes["material"]
    sz_bone, sz_morph = sizes["bone"], sizes["morph"]
    fmt_tex = _SIGNED_FMT[sz_tex]
    fmt_mat = _SIGNED_FMT[sz_mat]
    fmt_bone = _SIGNED_FMT[sz_bone]
    fmt_morph = _SIGNED_FMT[sz_morph]

    # ヘッダ: "PMX " + バージョン + グローバル設定 8 バイト
    yield PMX_SIGNATURE + struct.pack("<f", PMX_VERSION) + bytes(
        [8, ENCODING_UTF16LE, 0, sz_vertex, sz_tex, sz_mat, sz_bone, sz_morph, sizes["rigid"]])

    yield _pack_text(model.name) + _pack_text(model.name_e) + _pack_text(model.comment) + _pack_text(model.comment_e)

    # 頂点（全て BDEF1）
    n = len(prep.positions)
    dt = np.dtype([("pos", "<f4", (3,)), ("nrm", "<f4", (3,)), ("uv", "<f4", (2,)),
                   ("wtype", "u1"), ("bone", _SIGNED_DTYPE[sz_bone]), ("edge", "<f4")])
    yield struct.pack("<i", n)
    if n:
        rec = np.empty(n, dtype=dt)
        rec["pos"] = prep.positions
        rec["nrm"] = prep.normals
        rec["uv"] = prep.uvs
        rec["wtype"] = 0
        rec["bone"] = prep.bone_indices
        rec["edge"] = np.float32(model.edge_scale)
        yield rec.view(np.uint8).reshape(-1)

    # 面
    yield struct.pack("<i", len(prep.faces) * 3)
    if len(prep.faces):
        idx = np.ascontiguousarray(prep.faces, dtype=_UNSIGNED_DTYPE[sz_vertex])
        yield idx.view(np.uint8).reshape(-1)

    # テクスチャ
    yield struct.pack("<i", len(model.textures))
    for path in model.textures:
        yield _pack_text(path)

    # 材質
    yield struct.pack("<i", len(model.materials))
    for mat in model.materials:
        flags = (int(bool(mat.double_sided))
                 | int(bool(mat.ground_shadow)) << 1
                 | int(bool(mat.self_shadow_map)) << 2
                 | int(bool(mat.self_shadow)) << 3
                 | int(bool(mat.edge)) << 4)
        parts = [
            _pack_text(mat.name), _pack_text(mat.name_e),
            struct.pack("<4f3ff3fB4ff", *mat.diffuse, *mat.specular, mat.shininess, *mat.ambient,
                        flags, *mat.edge_color, mat.edge_size),
            struct.pack(fmt_tex, int(mat.texture)),
            struct.pack(fmt_tex, int(mat.sphere)),
            struct.pack("<b", int(mat.sphere_mode)),
        ]
        if mat.toon_shared:
            parts.append(struct.pack("<bb", 1, int(mat.toon)))
        else:
            parts.append(struct.pack("<b", 0) + struct.pack(fmt_tex, int(mat.toon)))
        parts.append(_pack_text(mat.memo))
        parts.append(struct.pack("<i", int(mat.face_count) * 3))
        yield b"".join(parts)

    # ボーン（接続先は座標オフセット方式。IK・付与などは使わない）
    yield struct.pack("<i", len(model.bones))
    for bone in model.bones:
        flags = (int(bool(bone.rotatable)) << 1 | int(bool(bone.movable)) << 2
                 | int(bool(bone.visible)) << 3 | int(bool(bone.operable)) << 4)
        yield b"".join([
            _pack_text(bone.name), _pack_text(bone.name_e),
            struct.pack("<3f", *bone.position),
            struct.pack(fmt_bone, int(bone.parent)),
            struct.pack("<iH", int(bone.layer), flags),
            struct.pack("<3f", *bone.tail_offset),
        ])

    # モーフ（材質モーフ = 種別 8 のみ）
    yield struct.pack("<i", len(model.morphs))
    for morph in model.morphs:
        parts = [_pack_text(morph.name), _pack_text(morph.name_e),
                 struct.pack("<bbi", int(morph.panel), 8, len(morph.offsets))]
        for off in morph.offsets:
            parts.append(struct.pack(fmt_mat, int(off.material)))
            parts.append(struct.pack("<b4f3ff3f4ff4f4f4f", int(off.operation), *off.diffuse, *off.specular,
                                     off.shininess, *off.ambient, *off.edge_color, off.edge_size,
                                     *off.texture_factor, *off.sphere_factor, *off.toon_factor))
        yield b"".join(parts)

    # 表示枠
    yield struct.pack("<i", len(model.display_frames))
    for frame in model.display_frames:
        parts = [_pack_text(frame.name), _pack_text(frame.name_e),
                 struct.pack("<Bi", int(bool(frame.special)), len(frame.items))]
        for kind, idx in frame.items:
            parts.append(struct.pack("<B", int(kind)) + struct.pack(fmt_bone if kind == 0 else fmt_morph, int(idx)))
        yield b"".join(parts)

    # 剛体・ジョイント（0 個）
    yield struct.pack("<ii", 0, 0)


def to_bytes(model, strict: bool = False) -> bytes:
    """PMX をメモリ上に作って返す（テスト・デバッグ用。大きいモデルでは save() を使う）。"""
    prep, errors, warnings = _inspect(model)
    _raise_if_bad(errors, warnings, strict)
    return b"".join(bytes(chunk) if not isinstance(chunk, bytes) else chunk
                    for chunk in _iter_chunks(model, prep, _index_sizes(model)))


def _raise_if_bad(errors: List[str], warnings: List[str], strict: bool) -> None:
    problems = list(errors)
    if strict:
        problems += [T("(warning treated as error) ") + w for w in warnings]
    if problems:
        raise ValueError(T("This data cannot be written to PMX (%d problems):\n") % len(problems)
                         + "\n".join(" - " + p for p in problems))


def save(path, model, strict: bool = False) -> SaveInfo:
    """model を PMX 2.0 として path に書く。

    書く前に検査し、エラーがあれば ValueError で止める（ファイルは作らない）。
    strict=True のときは警告もエラー扱いにする。
    書き出しは一時ファイルに行ってから置き換えるので、途中で失敗しても壊れたファイルは残らない。
    """
    started = time.perf_counter()
    path = os.fspath(path)
    prep, errors, warnings = _inspect(model)
    _raise_if_bad(errors, warnings, strict)
    sizes = _index_sizes(model)

    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp_path = "%s.tmp%d" % (path, os.getpid())
    try:
        with open(tmp_path, "wb") as fh:
            for chunk in _iter_chunks(model, prep, sizes):
                fh.write(chunk)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise
    return SaveInfo(
        path=path,
        size_bytes=os.path.getsize(path),
        version=PMX_VERSION,
        vertex_count=len(prep.positions),
        face_count=len(prep.faces),
        material_count=len(model.materials),
        texture_count=len(model.textures),
        bone_count=len(model.bones),
        morph_count=len(model.morphs),
        index_sizes=sizes,
        warnings=warnings,
        elapsed_sec=time.perf_counter() - started,
    )
