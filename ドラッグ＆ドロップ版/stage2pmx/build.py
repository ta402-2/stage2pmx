# -*- coding: utf-8 -*-
"""
build.py
--------
集めたジオメトリ(collect.py)・材質(materials.py)・パーツ(parts.py)から PmxModel を組み立て、
PMX に書き出して読み戻し検証するところまでの流れ（run）を持つ。

PmxModel には「PMX にそのまま書く値」を入れる（pmx_model.py の契約）:
  位置 : (x, y, z) -> (x, z, y) * scale      法線 : (x, y, z) -> (x, z, y)
  UV   : (u, v) -> (u, 1 - v)
  面   : Blender の頂点順を反転して書く（ワールド行列の行列式が負のときは反転しない）
  並び : 材質ごとに面を連続して並べる。材質の順は 不透明 -> 画像の透明部分 -> 半透明
"""

import hashlib
import os
import re
import time
import traceback

import numpy as np

from . import collect as collect_mod
from . import materials as M
from . import parts as parts_mod
from .i18n import T
from .images import ImageExporter
from .options import VERSION
from .pmx_model import (Bone, DisplayFrame, Material, MaterialMorphOffset, Morph, PmxModel)
from .util import safe_file_stem, ascii_stem, UniqueNames, unique_strings, cp932_ok, io_error_text


class _EnglishNames:
    """英語表示の MMD で「Null_番号」とだけ出ないように、パーツのボーンとモーフに英語名を付ける。
    英数字だけの名前は(空白を _ にして)そのまま使う。日本語を含む名前は、無理に英字に直すとどのパーツか
    分からなくなるので、fallback(日本語の名前)をそのまま英語名の欄にも入れる(英語表示の MMD でも日本語は表示される)。
    重複は _2, _3 … で区別する(大文字小文字は区別しない)。"""

    def __init__(self, reserved=()):
        self._used = {r.lower() for r in reserved}

    def take(self, name, ascii_prefix="", fallback=""):
        s = (name or "").strip()
        if s and s.isascii():
            cand = ascii_prefix + re.sub(r"\s+", "_", s)
        else:
            cand = (fallback or s or "").strip() or (ascii_prefix + "Part")
        base, n = cand, 1
        while cand.lower() in self._used:
            n += 1
            cand = "%s_%d" % (base, n)
        self._used.add(cand.lower())
        return cand

VERTEX_WARN = 100_000
VERTEX_DANGER = 500_000
EPS_DET_REL = 1e-9          # 行列式が、列の長さの積に対してこれ以下なら「つぶれている(大きさ0)」とみなす
COORD_WARN = 5000.0         # PMX の座標がこれを超えたら「非常に大きいステージ」と注意する(MMD の描画範囲の目安)
_CHUNK_ELEMS = 2_000_000    # 一度に変換する頂点(または面)の数の目安


# ---------------------------------------------------------------------------
# (ジオメトリ, スロット) の「ローカルの頂点と面」
# ---------------------------------------------------------------------------

class _Block:
    __slots__ = ("co", "nrm", "uv", "tris")


def _slot_block(geom, slot, uv_name, mapping):
    """スロットの三角形から、(位置, 法線, UV) が同じコーナーをまとめた頂点と面を作る（ローカル座標）。"""
    cache = geom.__dict__.setdefault("_blocks", {})
    hit = cache.get(slot)
    if hit is not None:
        return hit
    sel = np.nonzero(geom.tri_mat == slot)[0]
    tl = geom.tri_loops[sel]
    m = len(tl)
    loops = tl.reshape(-1)
    vi = geom.loop_vert[loops]
    nrm = geom.loop_nrm[loops]
    if uv_name is not None and uv_name in geom.uv:
        uv = geom.uv[uv_name][loops].astype(np.float64)
        if mapping is not None:
            uv = M.apply_mapping(uv, mapping)
        uvq = np.round(uv * 1e5).astype(np.int64)
    else:
        uv = np.zeros((len(loops), 2), dtype=np.float64)
        uvq = np.zeros((len(loops), 2), dtype=np.int64)
    key = np.concatenate([vi[:, None].astype(np.int64), np.round(nrm * 1e4).astype(np.int64), uvq], axis=1)
    _u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    b = _Block()
    b.co = geom.co[vi[first]].astype(np.float64)
    b.nrm = nrm[first].astype(np.float64)
    b.uv = uv[first]
    b.tris = inv.reshape(m, 3).astype(np.int64)
    cache[slot] = b
    return b


# ---------------------------------------------------------------------------
# パーツごとの頂点・面
# ---------------------------------------------------------------------------

class PartBuild:
    def __init__(self, part):
        self.part = part
        self.pos = np.zeros((0, 3), np.float32)
        self.nrm = np.zeros((0, 3), np.float32)
        self.uv = np.zeros((0, 2), np.float32)
        self.faces = {}        # matkey -> (M,3) int64（このパーツの頂点番号）
        self.variants = {}     # matkey -> Variant
        self.mat_order = []    # matkey の出現順
        self.n = 0
        self.skipped_degenerate = 0
        self.extension_warn = []


def build_part(part, items, resolver, opts, notes, split_materials_by_part):
    """items: [(Geometry, [Placement])]"""
    pb = PartBuild(part)
    scale = float(opts.scale)
    pos_chunks, nrm_chunks, uv_chunks = [], [], []
    face_chunks = {}
    offset = 0

    # 『影を落とさない』設定(オブジェクトの可視性 → 影 がオフ)の物は、同じ材質でも別の材質(地面影・セルフシャドウマップをオフ)にする
    expanded = []
    for geom, plist in items:
        for flag in (False, True):
            sub = [p for p in plist if bool(getattr(p, "noshadow", False)) == flag]
            if sub:
                expanded.append((geom, sub, flag))

    for geom, plist, noshadow in expanded:
        mats = np.stack([p.matrix for p in plist])         # (K,4,4)
        R = mats[:, :3, :3]
        t = mats[:, :3, 3]
        det = np.linalg.det(R)
        # 「大きさ0」の判定は、実際の大きさ(列の長さの積)との比で行う。0.0001 倍のような小さいだけのものは落とさない
        size = np.prod(np.linalg.norm(R, axis=1), axis=1)
        good = (size > 0) & (np.abs(det) > EPS_DET_REL * size)
        if not good.all():
            pb.skipped_degenerate += int((~good).sum())
            R, t, det = R[good], t[good], det[good]
        K = len(R)
        if K == 0:
            continue
        invT = np.transpose(np.linalg.inv(R), (0, 2, 1))
        det_pos = det > 0

        for slot in geom.used_slots():
            variant, uv_name = resolver.get(geom, slot)
            blk = _slot_block(geom, slot, uv_name, variant.mapping)
            n = len(blk.co)
            m = len(blk.tris)
            if n == 0 or m == 0:
                continue
            # UV が [0,1] の外に出ていて、画像が REPEAT でない場合の注意
            if variant.texture_rel and variant.extension != "REPEAT" and (blk.uv.min() < -1e-3 or blk.uv.max() > 1 + 1e-3):
                ext_ja = {"EXTEND": T("stretching the edge pixels (EXTEND)"), "CLIP": T("hiding the outside area (CLIP)"), "MIRROR": T("mirroring the outside area (MIRROR)")}.get(variant.extension, variant.extension)
                notes.warn(
                    T("The image of material '%s' is set to %s, but the UVs go outside 0-1. MMD repeats the image, so it may look different. "
                      "Where this matters, keep the UVs within 0-1") % (variant.name, ext_ja)
                )

            mk = (variant.key, part.key if split_materials_by_part else None, bool(noshadow))
            if mk not in pb.variants:
                pb.variants[mk] = variant
                pb.mat_order.append(mk)

            uvo = np.empty((n, 2), dtype=np.float32)
            uvo[:, 0] = blk.uv[:, 0]
            uvo[:, 1] = 1.0 - blk.uv[:, 1]
            rev = blk.tris[:, ::-1]
            # 配置が多いときにメモリを使いすぎないよう、一度に処理する数を区切る
            kc = max(1, _CHUNK_ELEMS // max(n, m))
            for k0 in range(0, K, kc):
                Rk, tk, dk = R[k0:k0 + kc], t[k0:k0 + kc], det_pos[k0:k0 + kc]
                invTk = invT[k0:k0 + kc]
                Kc = len(Rk)
                P = np.einsum("kij,nj->kni", Rk, blk.co) + tk[:, None, :]
                N = np.einsum("kij,nj->kni", invTk, blk.nrm)
                ln = np.linalg.norm(N, axis=2, keepdims=True)
                N = N / np.where(ln < 1e-12, 1.0, ln)
                pos = (P[..., [0, 2, 1]] * scale).reshape(-1, 3).astype(np.float32)
                nrm = N[..., [0, 2, 1]].reshape(-1, 3).astype(np.float32)
                uv_all = np.tile(uvo, (Kc, 1))
                base = offset + np.arange(Kc, dtype=np.int64) * n
                faces = np.where(dk[:, None, None], rev[None, :, :], blk.tris[None, :, :]) + base[:, None, None]
                face_chunks.setdefault(mk, []).append(faces.reshape(-1, 3).astype(np.int32))
                pos_chunks.append(pos)
                nrm_chunks.append(nrm)
                uv_chunks.append(uv_all)
                offset += Kc * n

    if pos_chunks:
        pb.pos = np.concatenate(pos_chunks)
        pb.nrm = np.concatenate(nrm_chunks)
        pb.uv = np.concatenate(uv_chunks)
        bad = ~(np.isfinite(pb.pos).all(axis=1) & np.isfinite(pb.nrm).all(axis=1) & np.isfinite(pb.uv).all(axis=1))
        if bad.any():
            # NaN/Inf があると MMD が読めなくなる。0 に置き換えて知らせる
            pb.pos[~np.isfinite(pb.pos)] = 0.0
            pb.nrm[~np.isfinite(pb.nrm)] = 0.0
            pb.uv[~np.isfinite(pb.uv)] = 0.0
            notes.warn(T("Part '%s' had %d vertices with non-numeric coordinates (NaN/infinity), so they were replaced with 0") % (part.name, int(bad.sum())),
                       plan=T("Part '%s' has %d vertices with non-numeric coordinates (NaN/infinity), so they will be replaced with 0") % (part.name, int(bad.sum())))
    pb.n = offset
    for mk, chunks in face_chunks.items():
        pb.faces[mk] = np.concatenate(chunks)
    return pb


# ---------------------------------------------------------------------------
# 大きすぎるパーツを、ファイル分割のために細かく分ける
# ---------------------------------------------------------------------------

def _placement_vertex_count(geom, resolver):
    n = 0
    for slot in geom.used_slots():
        variant, uv_name = resolver.get(geom, slot)
        n += len(_slot_block(geom, slot, uv_name, variant.mapping).co)
    return n


def decompose_part(part, items, resolver, opts, notes, split_by_part, limit):
    """1つで limit を超えるパーツを、持ち主オブジェクト単位（それでも大きければ配置の個数）で
    <名前>_1, <名前>_2 ... に分け、それぞれ組み立てて返す。"""
    from .parts import Part
    units = []   # (owner, geom, [placements], 1配置あたりの頂点数)
    for geom, plist in items:
        per_owner = {}
        for pl in plist:
            per_owner.setdefault(pl.owner, []).append(pl)
        v1 = max(1, _placement_vertex_count(geom, resolver))
        for owner, pls in per_owner.items():
            units.append((owner, geom, pls, v1))

    chunks = []          # [(owners, [(geom, [placements])], 頂点数)]
    cur_owners, cur_items, cur_n = [], [], 0

    def flush():
        nonlocal cur_owners, cur_items, cur_n
        if cur_items:
            chunks.append((cur_owners, cur_items, cur_n))
        cur_owners, cur_items, cur_n = [], [], 0

    for owner, geom, pls, v1 in units:
        total = v1 * len(pls)
        if total > limit and len(pls) > 1:
            flush()
            per = max(1, limit // v1)
            for i in range(0, len(pls), per):
                sub = pls[i:i + per]
                chunks.append(([owner], [(geom, sub)], v1 * len(sub)))
            continue
        if cur_items and cur_n + total > limit:
            flush()
        cur_items.append((geom, pls))
        if owner not in cur_owners:
            cur_owners.append(owner)
        cur_n += total
    flush()

    out = []
    for k, (owners, its, _n) in enumerate(chunks, 1):
        sub = Part("%s_%d" % (part.key, k), "%s_%d" % (part.name, k))
        sub.top_object = None
        sub.origin = part.origin
        sub.sources = list(owners)
        out.append(build_part(sub, its, resolver, opts, notes, split_by_part))
    return out


# ---------------------------------------------------------------------------
# PMX ファイル 1 つ分の組み立て
# ---------------------------------------------------------------------------

def _clean_name(name):
    """PMX の名前欄に入れられない制御文字(改行など)を除く。"""
    out = "".join(("_" if (ord(c) < 32 or ord(c) == 127) else c) for c in str(name)).strip()
    return out or "材質"  # noqa: i18n


def _tex_path(rel):
    return rel.replace("/", "\\")


def assemble_file(model_name, file_index, n_files, pbs, opts, notes, camera_pmx, comment):
    """PartBuild のリストから PmxModel を作る。戻り値: (PmxModel, 材質情報のリスト)"""
    part_list = [pb.part for pb in pbs]
    parts_mod.allocate_names(part_list, opts)

    name = model_name if n_files == 1 else "%s (%d/%d)" % (model_name, file_index + 1, n_files)
    # 英語名: 英数字の名前はそのまま、日本語の名前は日本語のまま(英語表示の MMD で「1_457289」のような名前にならないように)
    model = PmxModel(name=name, name_e=_EnglishNames().take(name, fallback=name), comment=comment)

    # ---- 頂点 ----
    offs = []
    o = 0
    for pb in pbs:
        offs.append(o)
        o += pb.n
    total_v = o
    if total_v:
        model.positions = np.concatenate([pb.pos for pb in pbs]).astype(np.float32)
        model.normals = np.concatenate([pb.nrm for pb in pbs]).astype(np.float32)
        model.uvs = np.concatenate([pb.uv for pb in pbs]).astype(np.float32)
    else:
        model.positions = np.zeros((0, 3), np.float32)
        model.normals = np.zeros((0, 3), np.float32)
        model.uvs = np.zeros((0, 2), np.float32)
    model.edge_scale = 1.0

    # ---- ボーン ----
    eng_bones = _EnglishNames(reserved=(parts_mod.ROOT_BONE_E,))
    eng_morphs = _EnglishNames()
    eng_mats = _EnglishNames()
    bones = [Bone(name=parts_mod.ROOT_BONE, name_e=parts_mod.ROOT_BONE_E, position=(0.0, 0.0, 0.0),
                  parent=-1, tail_offset=(0.0, 5.0, 0.0))]
    bone_of_part = {}
    if opts.part_bones:
        for pb in pbs:
            p = pb.part
            if pb.n:
                lo, hi = pb.pos.min(axis=0), pb.pos.max(axis=0)
            else:
                lo = hi = np.zeros(3, np.float32)
            if p.origin is not None:
                s = float(opts.scale)
                position = (p.origin[0] * s, p.origin[2] * s, p.origin[1] * s)
            else:
                position = (float((lo[0] + hi[0]) / 2), float(lo[1]), float((lo[2] + hi[2]) / 2))
            height = float(hi[1] - lo[1])
            tail = min(max(height * 0.25, 0.5), 5.0)
            bones.append(Bone(name=p.bone_name, name_e=eng_bones.take(p.name, fallback=p.bone_name),
                              position=position, parent=0, tail_offset=(0.0, tail, 0.0)))
            p.bone_index = len(bones) - 1
            bone_of_part[p.key] = p.bone_index
    model.bones = bones
    bi = np.zeros(total_v, dtype=np.int32)
    if opts.part_bones:
        for pb, off in zip(pbs, offs):
            bi[off:off + pb.n] = pb.part.bone_index
    model.bone_indices = bi

    # ---- 材質の並び ----
    # matkey -> {variant, part, faces[], first_index}
    entries = {}
    seq = 0
    for pb, off in zip(pbs, offs):
        for mk in pb.mat_order:
            e = entries.get(mk)
            if e is None:
                e = {"mk": mk, "variant": pb.variants[mk], "part": pb.part if mk[1] is not None else None,
                     "faces": [], "seq": seq, "part_order": pb.part.order, "parts": [], "noshadow": bool(mk[2])}
                entries[mk] = e
                seq += 1
            e["faces"].append(pb.faces[mk] + off)
            if pb.part not in e["parts"]:
                e["parts"].append(pb.part)
    elist = list(entries.values())
    for e in elist:
        e["faces"] = np.concatenate(e["faces"])
        e["n_faces"] = len(e["faces"])
        e["dist"] = 0.0
        if camera_pmx is not None and e["variant"].draw_class > 0 and total_v:
            idx = np.unique(e["faces"].reshape(-1))
            c = model.positions[idx].mean(axis=0)
            e["dist"] = float(np.linalg.norm(c - camera_pmx))
    elist.sort(key=lambda e: (e["variant"].draw_class, -e["dist"] if e["variant"].draw_class > 0 else 0.0,
                              e["part_order"], e["seq"]))

    # ---- テクスチャ・材質 ----
    textures = []
    tex_index = {}
    used_names = set()
    mat_infos = []
    pmx_mats = []
    for i, e in enumerate(elist):
        v = e["variant"]
        tex = -1
        if v.texture_rel:
            path = _tex_path(v.texture_rel)
            if path not in tex_index:
                tex_index[path] = len(textures)
                textures.append(path)
            tex = tex_index[path]
        # 名前の重複は .001 形式で解消(作った名前が、別の材質の名前と重なってもいけない: 『Wood』『Wood』『Wood.001』)
        base = _clean_name(v.name)
        nm = base
        n = 0
        while nm in used_names:
            n += 1
            nm = "%s.%03d" % (base, n)
        used_names.add(nm)
        diffuse = tuple(float(c) for c in v.diffuse)
        alpha = float(v.alpha_value) if v.alpha_mode == M.ALPHA_VALUE else 1.0
        translucent = v.alpha_mode == M.ALPHA_VALUE and alpha < 0.999
        mat = Material(
            name=nm,
            name_e=eng_mats.take(nm, fallback=nm),
            diffuse=(diffuse[0], diffuse[1], diffuse[2], alpha),
            specular=M.DEFAULT_SPECULAR,
            shininess=M.DEFAULT_SHININESS,
            ambient=tuple(min(1.0, c * 0.5) for c in diffuse),
            double_sided=bool(v.double_sided),
            ground_shadow=not e["noshadow"],
            self_shadow_map=(not translucent) and not e["noshadow"],
            self_shadow=True,
            edge=False,
            edge_color=(0.0, 0.0, 0.0, 1.0),
            edge_size=1.0,
            texture=tex,
            sphere=-1,
            sphere_mode=0,
            toon_shared=False,   # MMD Tools のエクスポータが書く既定値（共有トゥーンなし・トゥーン画像なし）に合わせる
            toon=-1,
            memo=("stage2pmx: %s" % v.source_material) if v.source_material else "stage2pmx",
            face_count=int(e["n_faces"]),
        )
        pmx_mats.append(mat)
        mat_infos.append({
            "pmx_index": i,
            "pmx_name": nm,
            "part": (e["part"].name if e["part"] is not None else e["parts"][0].name),
            "parts": [p.name for p in e["parts"]],
            "source_material": v.source_material,
            "kind": v.kind,
            "texture": v.texture_rel,
            "texture_source": v.texture_source,
            "baked": bool(v.baked),
            "alpha_mode": v.alpha_mode if not (v.alpha_mode == M.ALPHA_VALUE and alpha >= 0.999) else M.ALPHA_OPAQUE,
            "alpha_value": alpha,
            "face_count": int(e["n_faces"]),
            "double_sided": bool(v.double_sided),
            "_entry": e,
        })
    model.materials = pmx_mats
    model.textures = textures
    model.faces = (np.concatenate([e["faces"] for e in elist]).astype(np.int32)
                   if elist else np.zeros((0, 3), np.int32))

    # ---- モーフ（パーツごとの「非表示」）----
    morphs = []
    if opts.part_morphs:
        for pb in pbs:
            p = pb.part
            offsets = []
            for i, e in enumerate(elist):
                if e["part"] is p:
                    offsets.append(MaterialMorphOffset(
                        material=i, operation=0,
                        diffuse=(1.0, 1.0, 1.0, 0.0),
                        edge_color=(1.0, 1.0, 1.0, 0.0),
                        edge_size=0.0,
                    ))
            if not offsets:
                continue
            morphs.append(Morph(name=p.morph_name, name_e=eng_morphs.take(p.name, ascii_prefix="hide_", fallback=p.morph_name),
                                panel=4, offsets=offsets))
            p.morph_index = len(morphs) - 1
    model.morphs = morphs

    # ---- 表示枠 ----
    frames = [
        DisplayFrame(name="Root", name_e="Root", special=True, items=[(0, 0)]),
        DisplayFrame(name="表情", name_e="Exp", special=True, items=[(1, i) for i in range(len(morphs))]),  # noqa: i18n
    ]
    if opts.part_bones and len(bones) > 1:
        idxs = list(range(1, len(bones)))
        chunk = 50
        for k in range(0, len(idxs), chunk):
            label = "パーツ" if len(idxs) <= chunk else "パーツ%d" % (k // chunk + 1)  # noqa: i18n
            frames.append(DisplayFrame(name=label, name_e="Parts" if len(idxs) <= chunk else "Parts%d" % (k // chunk + 1),
                                       special=False, items=[(0, j) for j in idxs[k:k + chunk]]))
    model.display_frames = frames

    for pb in pbs:
        pb.part.vertex_count = pb.n
    return model, mat_infos


# ---------------------------------------------------------------------------
# 書き出しと読み戻し
# ---------------------------------------------------------------------------

def _write_pmx(path, model):
    from . import pmx_writer
    return pmx_writer.save(path, model)


def _readback(path, model, out_dir):
    """書いた PMX を読み直して検証する。戻り値 {"ok": bool, "problems": [str]}"""
    problems = []
    try:
        from . import pmx_reader
    except ImportError as exc:
        return {"ok": False, "problems": [T("Could not load the read-back module (pmx_reader): %s") % exc]}
    try:
        res = pmx_reader.validate(path)
        problems.extend(_normalize_validate(res))
    except Exception as exc:  # noqa: BLE001
        problems.append(T("Exception during PMX validation (validate): %s: %s") % (type(exc).__name__, exc))
    try:
        loaded = pmx_reader.load(path)
        def _n(obj, attr):
            v = getattr(obj, attr, None)
            return len(v) if v is not None else 0
        pairs = (
            (T("vertex"), model.vertex_count(), loaded.vertex_count() if hasattr(loaded, "vertex_count") else _n(loaded, "positions")),
            (T("face"), model.face_count(), loaded.face_count() if hasattr(loaded, "face_count") else _n(loaded, "faces")),
            (T("material"), len(model.materials), _n(loaded, "materials")),
            (T("bone"), len(model.bones), _n(loaded, "bones")),
            (T("morph"), len(model.morphs), _n(loaded, "morphs")),
            (T("texture"), len(model.textures), _n(loaded, "textures")),
        )
        for label, a, b in pairs:
            if int(a) != int(b):
                problems.append(T("The %s count read back differs from the count written (written %d / read back %d)") % (label, a, b))
        base = os.path.dirname(path)
        for t in loaded.textures:
            p = os.path.join(base, str(t).replace("\\", os.sep))
            if not os.path.isfile(p):
                problems.append(T("A texture referenced by the PMX does not exist: %s") % t)
    except Exception as exc:  # noqa: BLE001
        problems.append(T("Failed to read the PMX back: %s: %s") % (type(exc).__name__, exc))
    return {"ok": not problems, "problems": problems}


def _normalize_validate(res):
    """pmx_reader.validate の戻り値（list / (ok, list) / dict / bool / None）を問題のリストに直す。"""
    if res is None:
        return []
    if isinstance(res, bool):
        return [] if res else [T("PMX validation failed")]
    if isinstance(res, dict):
        for k in ("problems", "errors"):
            if k in res:
                return [str(x) for x in (res[k] or [])]
        return []
    if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], bool):
        return [] if res[0] else [str(x) for x in (res[1] or [T("PMX validation failed")])]
    if isinstance(res, (list, tuple)):
        return [str(x) for x in res]
    for attr in ("errors", "problems"):
        if hasattr(res, attr):
            return [str(x) for x in (getattr(res, attr) or [])]
    return []


# ---------------------------------------------------------------------------
# 全体の流れ
# ---------------------------------------------------------------------------

def run(context, opts, out_dir, notes, mode="convert", blend_label="", previous=None):
    """変換（mode='convert'）または、書き出さない見積もり（mode='check'）。
    previous: 前回の report.json の中身(あれば)。前回の変換が書いた PMX かどうかの判定(written_files)に使う。
    戻り値: レポート用の dict（report.py が report.json / txt にする）。"""
    t0 = time.time()
    opts = opts.normalized()
    plan = (mode == "check")
    notes.plan_mode = plan

    result = {
        "version": VERSION, "ok": False, "mode": mode, "blend": blend_label, "out_dir": out_dir,
        "pmx_files": [], "elapsed_sec": 0.0,
        "counts": {"vertices": 0, "faces": 0, "materials": 0, "textures": 0, "bones": 0, "morphs": 0},
        "parts": [], "materials": [], "excluded": [], "textures": [],
        "auto_fixed": [], "warnings": [], "manual": [], "details": [],
        "readback": {"ok": False, "problems": []},
        "previews": {"before": None, "after": None},
        "options": opts.to_dict(),
        "info": {}, "files": [],
        # 前回までに書いた PMX の指紋(ファイル名 -> sha256)。手直しされた PMX を上書き・削除しないための記録
        "written_files": dict((previous or {}).get("written_files") or {}),
        # 前回までに textures/ に書いたファイル名。利用者が置いた別のファイルを上書きしないための記録
        "written_textures": list((previous or {}).get("written_textures") or []),
    }
    prev_written = dict(result["written_files"])

    model_name = safe_file_stem(opts.model_name or _stem(blend_label) or "Stage")
    result["model_name"] = model_name
    # PMX のファイル名は MMD(日本語版 Windows の ANSI アプリ)で開ける文字だけにする(モデル名の欄はそのまま)
    file_stem = model_name
    if not cp932_ok(model_name):
        file_stem = ascii_stem(model_name)
        if file_stem.startswith("tex_"):
            file_stem = "Stage_" + file_stem[4:]
        notes.fixed(
            T("Model name '%s' contains characters that MMD (Japanese Windows) cannot handle, so the PMX file was named '%s.pmx' (the model name inside the PMX is unchanged)") % (model_name, file_stem),
            T("Model name '%s' contains characters that MMD (Japanese Windows) cannot handle, so the PMX file will be named '%s.pmx' (the model name inside the PMX will not change)") % (model_name, file_stem),
        )
    result["file_stem"] = file_stem
    abs_out = os.path.abspath(out_dir)
    if not cp932_ok(abs_out):
        notes.warn(T("The output folder path '%s' contains characters (such as emoji) that MMD (Japanese Windows) cannot handle. MMD may fail to open the PMX, so export to a folder with a different name") % abs_out)
    if len(abs_out) > 200:
        notes.warn(T('The output folder path is long (%d characters), so on Windows the images in the textures folder may fail to open. Export to a shorter location (for example, directly on the desktop)') % len(abs_out))

    notes.progress(3, T("Reading the scene"))
    M.clear_cache()
    exporter = ImageExporter(out_dir, opts.source_blend, notes, write=not plan,
                             owned=(previous or {}).get("written_textures") or [])
    col = collect_mod.collect(context, opts, notes, want_bake_meshes=(opts.bake and not plan))
    result["excluded"] = col.excluded
    result["info"] = {
        "lights": col.stats["lights"], "cameras": col.stats["cameras"], "instances": col.stats["instances"],
        "geometries": len(col.geoms), "placements": len(col.placements),
    }
    import bpy
    placed_owners = {p.owner for p in col.placements}
    for name in unique_strings(col.stats["no_faces"]):
        if name in placed_owners:
            continue   # 土台自体には面が無くても、複製(インスタンス)は PMX に入っている(草原の土台など)
        ob = bpy.data.objects.get(name)
        if ob is not None and ob.type in ("CURVE", "FONT"):
            hint = T("Set a Bevel depth in the Geometry panel of the curve to give it thickness, and it will be included in the PMX")
        elif ob is not None and ob.type == "META":
            hint = T("The metaball produces no shape (adjust its size or threshold)")
        else:
            hint = T("Add faces, or add thickness with a Solidify modifier, and it will be included in the PMX")
        notes.warn(T("'%s' has no faces (edges only), so it is not included in the PMX. %s") % (name, hint))
    if col.stats.get("wire_display"):
        names = col.stats["wire_display"]
        if len(names) > 10:
            notes.detail(T("Objects with display type 'Wire' or 'Bounds'"), names)
        notes.warn(
            T("%d objects have the display type 'Wire' or 'Bounds' (outline only). They are included in the conversion. If you do not need them (for example, collision shapes), "
              "hide them (eye icon) or disable them in renders (camera icon): %s%s")
            % (len(names), T(", ").join(names[:10]), T(" and others") if len(names) > 10 else "")
        )
    if col.view_render_diff:
        items = sorted(col.view_render_diff.items())
        if len(items) > 8:
            notes.detail(T("Objects whose modifier settings differ between viewport and render"), ["%s: %s" % (o, T(", ").join(d)) for o, d in items])
        lines = [T("'%s': %s") % (o, T(", ").join(d)) for o, d in items[:8]]
        if len(items) > 8:
            lines.append(T("%d more objects") % (len(items) - 8))
        notes.warn(
            T("Some objects have modifier settings that differ between the viewport and the render. The PMX is built with the viewport settings, so its shape (level of detail) differs from the render. "
              "To get the same shape as the render, match the viewport settings to the render settings and convert again (raising subdivision levels adds vertices).\n  ")
            + "\n  ".join(lines)
        )
    # ヘアカーブ(Curves)をメッシュにして入れたことと、入れられなかったもの
    if col.hair_info:
        hi = sorted(col.hair_info.items())
        total_strands = sum(d["strands"] for _n, d in hi)
        total_v = sum(d["vertices"] for _n, d in hi)
        for name, d in hi:
            notes.fixed(
                T("'%s' is a hair curves object (the new Curves hair) with %d strands. PMX cannot draw lines, so it was imported as a mesh of thin triangular tubes (%d points per strand, radius %g m)")
                % (name, d["strands"], d["points_out"], d["radius"]),
                T("'%s' is a hair curves object (the new Curves hair) with %d strands. PMX cannot draw lines, so it will be imported as a mesh of thin triangular tubes (%d points per strand, radius %g m)")
                % (name, d["strands"], d["points_out"], d["radius"]),
            )
        no_rad = [n for n, d in hi if not d["radius_from_data"]]
        pts = sorted({d["points_out"] for _n, d in hi})
        _pts_txt = T("%s to %s") % (pts[0], pts[-1]) if len(pts) > 1 else str(pts[0])
        _hair_names = T(", ").join(n for n, _d in hi[:8])
        _hair_more = T(" and %d more") % (len(hi) - 8) if len(hi) > 8 else ""

        def _fill(done):
            no_rad_txt = ""
            if no_rad:
                tmpl = (T("For objects with no thickness (radius) in the source data (%s), tubes with a radius of %g m were made. To make them thinner or thicker, add a radius to the hair curves.\n  ")
                        if done else
                        T("For objects with no thickness (radius) in the source data (%s), tubes with a radius of %g m will be made. To make them thinner or thicker, add a radius to the hair curves.\n  "))
                no_rad_txt = tmpl % (T(", ").join(no_rad[:5]) + (T(" and %d more") % (len(no_rad) - 5) if len(no_rad) > 5 else ""), collect_mod.HAIR_DEFAULT_RADIUS)
            msg = (T("Hair curves (new hair): %d objects (%d strands in total) were imported as meshes of thin triangular tubes (%d vertices), because PMX cannot draw lines. "
                     "The bends of each strand are simplified to %s points, and changes in thickness or color from root to tip, and view-dependent thickness, are not reproduced. %s"
                     "More hair means more vertices (points per strand are reduced to stay within about %d vertices). Objects: %s%s")
                   if done else
                   T("Hair curves (new hair): %d objects (%d strands in total) will be imported as meshes of thin triangular tubes (%d vertices), because PMX cannot draw lines. "
                     "The bends of each strand will be simplified to %s points, and changes in thickness or color from root to tip, and view-dependent thickness, are not reproduced. %s"
                     "More hair means more vertices (points per strand are reduced to stay within about %d vertices). Objects: %s%s"))
            return msg % (len(hi), total_strands, total_v, _pts_txt, no_rad_txt, collect_mod.HAIR_VERTEX_BUDGET, _hair_names, _hair_more)
        notes.warn(_fill(True), plan=_fill(False))
        if len(hi) > 8:
            notes.detail(T("Hair curves imported as meshes"), [n for n, _d in hi])
    for name, why in sorted(col.hair_failed.items()):
        notes.warn(
            T("Hair curves '%s' could not be turned into a mesh, so they are not included in the PMX (%s).\n"
              "  How to fix: make a mesh with the 'Curve to Mesh' geometry node, or convert the hair curves to a mesh (select the object, then 'Object' menu > 'Convert' > 'Mesh').") % (name, why)
        )
    _ex = {}
    for e in col.excluded:
        _ex.setdefault(e["reason"], []).append(e["object"])
    unsup = [n for n in _ex.get("unsupported_type", [])]
    if unsup:
        notes.warn(
            T("%d objects of types that PMX cannot represent (point cloud, volume, Grease Pencil) are not included: %s%s. If you need them for the look, convert them to meshes in Blender and convert again")
            % (len(unsup), T(", ").join(unsup[:8]), T(" and %d more") % (len(unsup) - 8) if len(unsup) > 8 else "")
        )
        if len(unsup) > 8:
            notes.detail(T("Objects of types that PMX cannot represent"), unsup)
    hold = _ex.get("holdout", [])
    if hold:
        notes.warn(
            T("%d holdout objects (set to cut a hole in renders) are not included in the PMX: %s%s. "
              "PMX has no way to represent a hole. To keep their shape, turn off holdout and convert again")
            % (len(hold), T(", ").join(hold[:8]), T(" and %d more") % (len(hold) - 8) if len(hold) > 8 else "")
        )
        if len(hold) > 8:
            notes.detail(T("Holdout objects"), hold)

    _TYPE_LABEL = {"CURVE": T("a curve"), "FONT": T("a text object"), "SURFACE": T("a surface"), "META": T("a metaball")}
    _KIND_LABEL = {
        "コレクションインスタンス": T("collection instances"),  # noqa: i18n
        "ジオメトリノードのインスタンス": T("geometry nodes instances"),  # noqa: i18n
        "パーティクルの複製": T("particle duplicates"),  # noqa: i18n
        "頂点/面の複製": T("vertex/face duplicates"),  # noqa: i18n
    }
    for owner, st in col.owner_stats.items():
        if st["type"] in _TYPE_LABEL:
            notes.fixed(T("'%s' is %s, so it was imported as a mesh") % (owner, _TYPE_LABEL[st["type"]]),
                        T("'%s' is %s, so it will be imported as a mesh") % (owner, _TYPE_LABEL[st["type"]]))
        for kind, n in st["kinds"].items():
            extra = (T(" (source collections: %s)") % T(", ").join(sorted(st["sources"]))) if (kind == "コレクションインスタンス" and st["sources"]) else ""  # noqa: i18n
            what = _KIND_LABEL.get(kind, kind)
            args = {"owner": owner, "what": what, "n": n, "extra": extra}
            notes.fixed(T("'%(owner)s': imported %(what)s%(extra)s as actual meshes, one by one (count: %(n)d)") % args,
                        T("'%(owner)s': will import %(what)s%(extra)s as actual meshes, one by one (count: %(n)d)") % args)
        if st["neg"]:
            notes.fixed(T("'%s' has a negative (mirrored) scale. Face directions were corrected so that faces are not flipped") % owner,
                        T("'%s' has a negative (mirrored) scale. Face directions will be corrected so that faces are not flipped") % owner)
    if col.unhid:
        notes.fixed(T("'Include hidden objects' is on, so hidden objects, render-disabled objects and objects excluded from the view layer were also included"),
                    T("'Include hidden objects' is on, so hidden objects, render-disabled objects and objects excluded from the view layer will also be included"))

    if not col.placements:
        notes.need_manual(
            T("No geometry that can go into a PMX was found. Check whether the target objects are hidden with the eye icon, hidden with the monitor icon, "
              "disabled in renders (camera icon), or excluded from the view layer (collection unchecked), "
              "or turn on 'Include hidden objects'.")
        )
        return _finish(result, notes, t0, [], [], opts)

    resolver = M.Resolver(context, opts, notes, exporter, plan_mode=plan)
    notes.progress(25, T("Checking materials"))
    resolver.prepare(list(col.geoms.values()))

    notes.progress(72, T("Building parts"))
    parts, placement_parts = parts_mod.assign_parts(col, context.scene, opts, notes)

    items_by_part = {p.key: {} for p in parts}
    for pl, part in zip(col.placements, placement_parts):
        g = col.geoms[pl.key]
        items_by_part[part.key].setdefault(id(g), (g, []))[1].append(pl)
    # 材質をパーツごとに分けるのは「非表示」モーフを作るとき(モーフが材質単位で効くため)。オフなら同じ材質をまとめて軽くする
    split_by_part = bool(opts.part_morphs)
    pbs = []
    for p in parts:
        items = list(items_by_part[p.key].values())
        pb = build_part(p, items, resolver, opts, notes, split_by_part)
        if pb.skipped_degenerate:
            notes.warn(T("Removed placements in '%s' with zero (collapsed) scale: %d") % (p.name, pb.skipped_degenerate),
                       plan=T("Placements in '%s' with zero (collapsed) scale that will be removed: %d") % (p.name, pb.skipped_degenerate))
        if pb.n == 0:
            continue
        pbs.append(pb)

    resolver.report_features()

    if not pbs:
        notes.need_manual(T("No faces could be made for the PMX."))
        return _finish(result, notes, t0, [], [], opts)

    # ---- ファイルの分け方 ----
    total_v = sum(pb.n for pb in pbs)
    groups = [pbs]
    if opts.split == "auto" and total_v > opts.split_max_vertices:
        # 1パーツで上限を超えるものは、持ち主オブジェクト(さらに配置)単位に細かくして分けられるようにする
        new_pbs = []
        for pb in pbs:
            if pb.n > opts.split_max_vertices:
                subs = decompose_part(pb.part, list(items_by_part[pb.part.key].values()), resolver, opts, notes,
                                      split_by_part, opts.split_max_vertices)
                if len(subs) > 1:
                    notes.fixed(
                        T("Part '%s' alone has %d vertices, over the limit, so it was split into %d smaller parts (%s_1 onward)") % (pb.part.name, pb.n, len(subs), pb.part.name),
                        T("Part '%s' alone has %d vertices, over the limit, so it will be split into %d smaller parts (%s_1 onward)") % (pb.part.name, pb.n, len(subs), pb.part.name),
                    )
                    new_pbs.extend(subs)
                    continue
            new_pbs.append(pb)
        pbs = new_pbs
        for i, pb in enumerate(pbs):
            pb.part.order = i
        parts = [pb.part for pb in pbs]
        groups = []
        cur, cur_n = [], 0
        for pb in pbs:
            if cur and cur_n + pb.n > opts.split_max_vertices:
                groups.append(cur)
                cur, cur_n = [], 0
            cur.append(pb)
            cur_n += pb.n
        if cur:
            groups.append(cur)
        notes.fixed(
            T("There are many vertices (%d), so the model was split into %d PMX files (up to %d vertices per file, split by part)") % (total_v, len(groups), opts.split_max_vertices),
            T("There are many vertices (%d), so the model will be split into %d PMX files (up to %d vertices per file, split by part)") % (total_v, len(groups), opts.split_max_vertices),
        )
        for g in groups:
            if len(g) == 1 and g[0].n > opts.split_max_vertices:
                notes.warn(T("Part '%s' alone has %d vertices, over the per-file limit (%d). This part stays in a single PMX") % (g[0].part.name, g[0].n, opts.split_max_vertices))
    # 頂点が Blender の評価後の頂点よりずっと増えたときは、なぜ増えたか(フラットシェード・UV の切れ目)と減らし方を添える
    increase_note = ""
    if total_v > VERTEX_WARN:
        bl_by_part = {}
        for pl, part in zip(col.placements, placement_parts):
            g = col.geoms.get(pl.key)
            if g is not None:
                bl_by_part[part.key] = bl_by_part.get(part.key, 0) + g.vertex_count
        bl_total = sum(bl_by_part.values())
        if bl_total and total_v > 1.3 * bl_total:
            rows = []
            for pb in pbs:
                b = bl_by_part.get(pb.part.key, 0)
                if b and pb.n - b > 0.05 * total_v:
                    rows.append((pb.n - b, pb.part.name, pb.n / float(b)))
            rows.sort(reverse=True)
            top_txt = (T("Parts with the largest increase: %s. ") % T(", ").join(T("%s (x%.1f)") % (n, r) for _d, n, r in rows[:3])) if rows else ""
            increase_note = (
                T("\n  The evaluated mesh in Blender has %d vertices, but PMX allows only one normal and one UV per vertex, so vertices are split where normals differ between faces (flat shading) and at UV seams, "
                  "giving %.1f times as many: %d. %s"
                  "Smooth shading (select the object, then 'Object' menu > 'Shade Smooth' or 'Shade Auto Smooth') reduces the vertex count (and also looks smoother).")
                % (bl_total, total_v / float(bl_total), total_v, top_txt)
            )
    if total_v > VERTEX_DANGER and opts.split != "auto":
        notes.warn(T("[Warning] The vertex count is very high: %d (guideline: %d or fewer). MMD is likely to be slow and unstable. "
                     "In the \"Stage→PMX\" tab of the sidebar (N key), set 'Split heavy stages' under Advanced settings to 'Split automatically' and convert again (on the command line, use --split auto)") % (total_v, VERTEX_DANGER) + increase_note)
    elif total_v > VERTEX_WARN and opts.split != "auto":
        notes.warn(T("[Caution] The vertex count is somewhat high: %d (guideline: %d or fewer). MMD may run slowly. "
                     "If it is slow, set 'Split heavy stages' under Advanced settings to 'Split automatically' and convert again (on the command line, use --split auto)") % (total_v, VERTEX_WARN) + increase_note)

    camera_pmx = None
    if col.camera_matrix is not None:
        t = col.camera_matrix[:3, 3]
        camera_pmx = np.array([t[0], t[2], t[1]], dtype=np.float32) * np.float32(opts.scale)

    comment = T("Converted from %(src)s with stage2pmx %(ver)s") % {"ver": VERSION, "src": os.path.basename(blend_label) if blend_label else T("(unsaved Blender file)")}

    files = []
    far_warned = False
    unique_files = UniqueNames()
    for gi, g in enumerate(groups):
        notes.progress(75 + 10 * gi / max(1, len(groups)), T("Building PMX (%d/%d)") % (gi + 1, len(groups)))
        model, mat_infos = assemble_file(model_name, gi, len(groups), g, opts, notes, camera_pmx, comment)
        if model.vertex_count():
            far = float(np.abs(model.positions).max())
            if far > COORD_WARN and not far_warned:
                far_warned = True
                notes.warn(
                    T("The stage is very large (up to %d in PMX coordinates). In MMD, distant areas may not be drawn and shadows may look coarse. "
                      "If this is a problem, lower 'Scale' under Advanced settings in the sidebar and convert again") % int(far)
                )
        fname = unique_files.take(file_stem if len(groups) == 1 else "%s_%d" % (file_stem, gi + 1), ".pmx")
        path = os.path.join(out_dir, fname)
        for pb in g:
            pb.part.pmx_file = path
        files.append({"path": path, "model": model, "materials": mat_infos, "parts": [pb.part for pb in g]})

    # ---- 書き出し・読み戻し ----
    rb_ok, rb_problems = True, []
    written = {}
    if not plan:
        os.makedirs(out_dir, exist_ok=True)
        cleanup_partial_outputs(out_dir)
        _remove_stale_pmx(out_dir, file_stem, {f["path"] for f in files}, prev_written, notes)
        for fi, f in enumerate(files):
            notes.progress(86 + 8 * fi / max(1, len(files)), T("Writing PMX (%d/%d)") % (fi + 1, len(files)))
            try:
                info, digest = _write_pmx_protected(f["path"], f["model"], prev_written, notes)
                written[os.path.basename(f["path"])] = digest
                for w in getattr(info, "warnings", []) or []:
                    notes.warn(T("PMX export note: %s") % w)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                if isinstance(exc, OSError):
                    notes.need_manual(T("Could not write the PMX: %s\n  How to fix: check the output folder (free space, permissions, sync software, or a file left open in PMX Editor or similar), then convert again.") % io_error_text(exc))
                else:
                    notes.need_manual(T("Could not write the PMX: %s") % exc)
                f["written"] = False
                rb_ok = False
                rb_problems.append(T("Export failed: %s") % exc)
                continue
            f["written"] = True
            notes.progress(94, T("Reading the written PMX back to verify it"))
            rb = _readback(f["path"], f["model"], out_dir)
            if not rb["ok"]:
                rb_ok = False
                rb_problems.extend(["%s: %s" % (os.path.basename(f["path"]), p) for p in rb["problems"]])
        result["written_files"] = written
        result["written_textures"] = sorted({os.path.basename(r["file"]) for r in exporter.records if r.get("file")})
    result["readback"] = {"ok": rb_ok, "problems": rb_problems}
    result["textures"] = list(exporter.records)
    return _finish(result, notes, t0, files, parts, opts, plan=plan)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _free_backup_name(path):
    base, ext = os.path.splitext(path)
    n = 1
    while True:
        cand = "%s.backup%d%s" % (base, n, ext)
        if not os.path.exists(cand):
            return cand
        n += 1


def _write_pmx_protected(path, model, prev_written, notes):
    """PMX を書く。同じ名前の PMX が既にあって、それが『前回の変換が書いたまま』でも『今回と同じ中身』でもなければ
    (PMX エディタで手直しした版かもしれない)、消さずに <名前>.backupN.pmx に退避してから書く。戻り値 (info, sha256)。"""
    new_path = path + ".new"
    info = _write_pmx(new_path, model)
    try:
        digest = _sha256_file(new_path)
        if os.path.exists(path):
            old = _sha256_file(path)
            if old != digest and prev_written.get(os.path.basename(path)) != old:
                bak = _free_backup_name(path)
                os.replace(path, bak)
                notes.warn(
                    T("The output folder contained '%s', which is not the result of the previous conversion (it may have been edited by hand). It was not deleted; it was renamed to '%s' before writing")
                    % (os.path.basename(path), os.path.basename(bak))
                )
        os.replace(new_path, path)
    except BaseException:
        try:
            os.remove(new_path)
        except OSError:
            pass
        raise
    return info, digest


def cleanup_partial_outputs(out_dir):
    """書き出しの途中で止められたときに残る一時ファイル(<名前>.pmx.new / .tmp<番号>)を消す。"""
    import re
    pat = re.compile(r"\.pmx\.(new(\.tmp\d+)?|tmp\d+)$")
    try:
        names = os.listdir(out_dir)
    except OSError:
        return
    for fn in names:
        if pat.search(fn):
            try:
                os.remove(os.path.join(out_dir, fn))
            except OSError:
                pass


def _remove_stale_pmx(out_dir, file_stem, keep, prev_written, notes):
    """前回の変換(分割した)で残った <名前>_1.pmx などを消す。前回の変換が書いたままのもの(指紋が一致)だけを消し、
    見覚えのない PMX(手直ししたもの・別の物)は消さずに知らせる。"""
    import re
    pat = re.compile(r"^%s(_\d+)?\.pmx$" % re.escape(file_stem))
    try:
        names = os.listdir(out_dir)
    except OSError:
        return
    for fn in names:
        p = os.path.join(out_dir, fn)
        if not pat.match(fn) or p in keep or not os.path.isfile(p):
            continue
        try:
            with open(p, "rb") as f:
                if f.read(4) != b"PMX ":
                    continue
            if prev_written.get(fn) and prev_written.get(fn) == _sha256_file(p):
                os.remove(p)
                notes.fixed(T("Deleted the old PMX '%s' left in the output folder by the previous conversion") % fn)
            else:
                notes.warn(T("The output folder still contains the PMX '%s', which is not a result of this conversion. It could not be confirmed as a previous result, so it was not deleted. "
                             "If it is an old split file, delete it by hand so that it is not loaded into MMD together with the new files") % fn)
        except OSError:
            pass


def _stem(path):
    if not path:
        return ""
    b = os.path.basename(path)
    return os.path.splitext(b)[0]


def _finish(result, notes, t0, files, parts, opts, plan=False):
    """集計して、report.json 用の dict を完成させる。"""
    c = result["counts"]
    mats, part_rows, pmx_files = [], [], []
    for f in files:
        model = f["model"]
        base = os.path.basename(f["path"])
        c["vertices"] += model.vertex_count()
        c["faces"] += model.face_count()
        c["materials"] += len(model.materials)
        c["textures"] += len(model.textures)
        c["bones"] += len(model.bones)
        c["morphs"] += len(model.morphs)
        pmx_files.append(f["path"])
        for mi in f["materials"]:
            mats.append({
                "pmx_file": base, "pmx_index": mi["pmx_index"], "pmx_name": mi["pmx_name"], "part": mi["part"],
                "source_material": mi["source_material"], "kind": mi["kind"], "texture": mi["texture"],
                "baked": mi["baked"], "alpha_mode": mi["alpha_mode"], "face_count": mi["face_count"],
                "parts": mi.get("parts", [mi["part"]]),
                "texture_source": mi.get("texture_source", ""), "alpha_value": mi.get("alpha_value", 1.0),
                "double_sided": mi.get("double_sided", True),
            })
        for p in f["parts"]:
            part_rows.append({
                "name": p.name, "pmx_file": base, "bone_index": p.bone_index, "morph_index": p.morph_index,
                "source_objects": list(p.sources), "vertex_count": int(p.vertex_count),
                "bone_name": p.bone_name, "morph_name": p.morph_name,
            })
    result["pmx_files"] = pmx_files if not plan else []
    result["files"] = [{"pmx_file": os.path.basename(f["path"]), "vertices": f["model"].vertex_count(),
                        "faces": f["model"].face_count(),
                        "sha256": result.get("written_files", {}).get(os.path.basename(f["path"]), "")} for f in files]
    result["materials"] = mats
    result["parts"] = part_rows
    result["auto_fixed"] = list(notes.auto_fixed)
    result["warnings"] = list(notes.warnings)
    result["manual"] = list(notes.manual)
    result["details"] = list(notes.details)
    result["ok"] = bool(files) and (plan or (result["readback"]["ok"] and all(f.get("written") for f in files)))
    result["elapsed_sec"] = max(0.01, round(time.time() - t0, 2))
    if plan:
        result["readback"] = {"ok": True, "problems": []}
    return result
