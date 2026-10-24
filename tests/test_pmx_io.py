"""
PMX 入出力（stage2pmx/pmx_writer.py と pmx_reader.py）のテスト。Blender 内で動かす。

実行:
    "/Applications/Blender.app/Contents/MacOS/Blender" -b --factory-startup \
        -P tests/test_pmx_io.py -- [--out <結果JSON>] [--work <作業フォルダ>] [--only <名前の一部>] [--no-big]

    numpy が入った Python でも動く（bpy が必要なケースだけ skip になる）。
    終了コード: 全部通れば 0、1つでも落ちれば 1。

何を確かめるか（MMD Tools は「答え合わせ役」としてだけ使う。writer/reader は MMD Tools を使わない）:
  (a) いろいろな PmxModel を書き、自前 reader で読み戻して全フィールド一致
      （空に近いもの / 多材質 / テクスチャあり / ボーン・材質モーフ・表示枠あり /
        頂点数 255,256,65535,65536 の境界 / ほかのインデックス種類の境界 / 日本語・絵文字の名前）
  (b) 同じファイルを MMD Tools の reader で読み、位置・法線・UV・面・材質・テクスチャ・ボーン・
      モーフ・表示枠が元のモデルと一致
  (c) MMD Tools 側で作った PMX（rich な合成モデル / 実モデル2体 / MMD Tools の importer→exporter の
      往復 / v0.1 の変換結果）を自前 reader で読み、MMD Tools の reader と全項目一致
  (d) ヘッダのバイト列（"PMX " / 2.0 / グローバル設定 8 バイト）を直接確認
  (e) 100万頂点・200万三角形の書き出し時間
  ほか: 書く前の検査（わざと壊したモデルで日本語エラーが出る）、reader/validate の異常検出、
        PMX 2.1（QDEF・フリップ・インパルス・ジョイント種別・ソフトボディ）、UTF-8、名前の整形、
        失敗時にファイルが残らないこと。

結果 JSON: {"test": "pmx_io", "ok": bool, "passed": n, "failed": n, "skipped": n,
            "cases": [{"name", "status": "pass"|"fail"|"skip", "seconds", "detail", "info"}], "perf": {...}}
"""

import argparse
import ast
import importlib
import importlib.util
import json
import os
import struct
import sys
import time
import traceback
import types

import numpy as np

sys.dont_write_bytecode = True      # __pycache__ を残さない
HERE = os.path.dirname(os.path.abspath(__file__))
ADDON_DIR = os.environ.get("S2P_ADDON_DIR") or os.path.join(os.path.dirname(HERE), "stage2pmx")   # 変異テスト用に差し替え可
SCRATCH = os.environ.get("S2P_SCRATCH") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "s2p_scratch")
_WORK_ROOT = os.environ.get("S2P_WORK") or os.path.join(SCRATCH, "s2p_v02")
DEFAULT_WORK = os.path.join(_WORK_ROOT, "pmx_io")
DEFAULT_MMD_TOOLS = os.environ.get("S2P_MMD_TOOLS_PATH") or os.path.join(SCRATCH, "blender_mmd_tools")
SAMPLE_DIR = os.path.join(DEFAULT_MMD_TOOLS, "samples", "pmx")
V01_STAGE_PMX = os.path.join(_WORK_ROOT, "v01", "test_stage", "test_stage.pmx")

try:
    import bpy  # noqa: F401
    HAVE_BPY = True
except Exception:
    HAVE_BPY = False


# ---------------------------------------------------------------------------
# 土台: ケースの登録と実行
# ---------------------------------------------------------------------------

class Skip(Exception):
    pass


NO_ORACLE = os.environ.get("S2P_NO_ORACLE") == "1"     # MMD Tools のソースが無いまま回す指定(run_tests_v2.sh の S2P_NO_ORACLE=1)。MMD Tools を使う項目は SKIP になる


class NoOracle:
    """答え合わせ(MMD Tools)なしで回すときの代わり。MMD Tools の reader・writer に触れた項目は、合格にせず SKIP にする。"""

    def __getattr__(self, name):
        raise Skip("S2P_NO_ORACLE=1: MMD Tools のソースが無いので、この項目(MMD Tools の reader との突き合わせ)は未実施")


CASES = []


def case(name):
    def deco(fn):
        CASES.append((name, fn))
        return fn
    return deco


class Ctx:
    def __init__(self, work, mmd_tools_path):
        self.work = work
        self.mmd_tools_path = mmd_tools_path
        self.perf = {}
        self.mods = None
        self.oracle = None
        self.oracle_how = None
        self.mmd_registered = False
        self.quick = False

    def path(self, *parts):
        p = os.path.join(self.work, *parts)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p


def read_bytes(path):
    with open(path, "rb") as fh:
        return fh.read()


def need(cond, message):
    if not cond:
        raise AssertionError(message)


def need_empty(problems, label):
    if problems:
        raise AssertionError("%s（%d 件）:\n  - %s" % (label, len(problems), "\n  - ".join(str(p) for p in problems[:15])))


# ---------------------------------------------------------------------------
# モジュールの読み込み
# ---------------------------------------------------------------------------

class Mods:
    pass


def load_addon_modules():
    """stage2pmx を、__init__.py を実行せずにパッケージとして読む（相対 import の確認も兼ねる）。"""
    pkg_name = "s2p_io_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [ADDON_DIR]
    sys.modules[pkg_name] = pkg
    m = Mods()
    m.model = importlib.import_module(pkg_name + ".pmx_model")
    m.writer = importlib.import_module(pkg_name + ".pmx_writer")
    m.reader = importlib.import_module(pkg_name + ".pmx_reader")
    return m


def load_oracle(ctx):
    """MMD Tools の pmx モジュール（答え合わせ専用）。Blender 内なら公式の import 経路で読む。"""
    if NO_ORACLE:
        return NoOracle(), "なし(S2P_NO_ORACLE=1。MMD Tools を使う項目は SKIP)"
    if not os.path.isfile(os.path.join(ctx.mmd_tools_path, "mmd_tools", "core", "pmx", "__init__.py")):
        raise RuntimeError("答え合わせ用の MMD Tools のソース(mmd_tools/core/pmx/__init__.py)が %s に無い。"
                           "ソースを置くか、無いまま回すなら S2P_NO_ORACLE=1 を付ける(MMD Tools を使う項目は未実施になる)" % ctx.mmd_tools_path)
    if "opencc" not in sys.modules:
        op = types.ModuleType("opencc")
        op.OpenCC = lambda *a, **k: None
        sys.modules["opencc"] = op
    if ctx.mmd_tools_path not in sys.path:
        sys.path.insert(0, ctx.mmd_tools_path)
    if HAVE_BPY:
        try:
            import mmd_tools  # noqa: F401
            from mmd_tools.core import pmx
            return pmx, "mmd_tools.core.pmx（公式の import）"
        except Exception:
            pass
    path = os.path.join(ctx.mmd_tools_path, "mmd_tools", "core", "pmx", "__init__.py")
    spec = importlib.util.spec_from_file_location("oracle_pmx", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["oracle_pmx"] = mod
    spec.loader.exec_module(mod)
    return mod, "ファイル直読み（bpy なし）"


def register_mmd_tools(ctx):
    if NO_ORACLE:
        raise Skip("S2P_NO_ORACLE=1: MMD Tools のソースが無いので、MMD Tools の読み込み機能を使う項目は未実施")
    if not HAVE_BPY:
        raise Skip("bpy が無い")
    if not ctx.mmd_registered:
        import mmd_tools
        mmd_tools.register()
        ctx.mmd_registered = True


# ---------------------------------------------------------------------------
# 作るデータ
# ---------------------------------------------------------------------------

def make_materials(PM, specs):
    mats = []
    for i, spec in enumerate(specs):
        spec = dict(spec)
        faces = spec.pop("faces")
        spec.setdefault("name", "材質%d" % i)
        mats.append(PM.Material(face_count=faces, **spec))
    return mats


def default_frames(PM, n_bones, n_morphs):
    frames = [PM.DisplayFrame("Root", "Root", True, [(0, 0)] if n_bones else []),
              PM.DisplayFrame("表情", "Exp", True, [(1, i) for i in range(n_morphs)])]
    if n_bones > 1:
        frames.append(PM.DisplayFrame("全ボーン", "All", False, [(0, i) for i in range(1, n_bones)]))
    return frames


def make_bones(PM, n, rng=None):
    bones = []
    for i in range(n):
        if i == 0:
            bones.append(PM.Bone(name="全ての親", name_e="Root", position=(0.0, 0.0, 0.0), parent=-1))
        else:
            pos = (float(i) * 0.5, float(i % 7), -float(i % 3))
            bones.append(PM.Bone(name="B%d" % i, name_e="bone%d" % i, position=pos,
                                 parent=(i - 1) // 2 if i > 1 else 0, layer=i % 4,
                                 tail_offset=(0.0, 0.5 + i % 2, 0.0),
                                 rotatable=bool(i % 2 == 0), movable=True, visible=True, operable=bool(i % 3)))
    return bones


def make_hide_morphs(PM, n, n_materials):
    morphs = []
    for i in range(n):
        offs = []
        if n_materials:
            offs.append(PM.MaterialMorphOffset(material=i % n_materials, operation=0,
                                               diffuse=(1.0, 1.0, 1.0, 0.0), edge_color=(1.0, 1.0, 1.0, 0.0),
                                               edge_size=0.0))
        morphs.append(PM.Morph(name="M%d" % i, name_e="hide%d" % i, panel=4, offsets=offs))
    return morphs


def make_model(mods, seed=1, n_vertices=40, mat_specs=None, bones=None, morphs=None, textures=None,
               frames=None, name="テストモデル", name_e="TestModel", comment="コメント\r\n二行目", comment_e="comment",
               edge_scale=1.0):
    PM = mods.model
    rng = np.random.default_rng(seed)
    if mat_specs is None:
        mat_specs = [{"faces": max(n_vertices, 1) if n_vertices >= 3 else 0}]
    total = sum(s["faces"] for s in mat_specs)
    positions = (rng.standard_normal((n_vertices, 3)) * 10).astype(np.float32)
    normals = rng.standard_normal((n_vertices, 3))
    if n_vertices:
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals.astype(np.float32)
    uvs = rng.random((n_vertices, 2)).astype(np.float32)
    if bones is None:
        bones = make_bones(PM, 2)
    if n_vertices:
        bone_indices = rng.integers(0, len(bones), n_vertices).astype(np.int32)
    else:
        bone_indices = np.zeros(0, np.int32)
    if total and n_vertices >= 3:
        faces = ((np.arange(total)[:, None] + np.array([0, 1, 2])) % n_vertices).astype(np.int32)
    else:
        faces = np.zeros((0, 3), np.int32)
    morphs = morphs if morphs is not None else []
    return PM.PmxModel(
        name=name, name_e=name_e, comment=comment, comment_e=comment_e,
        positions=positions, normals=normals, uvs=uvs, bone_indices=bone_indices, edge_scale=edge_scale,
        faces=faces, textures=list(textures or []), materials=make_materials(PM, mat_specs), bones=bones,
        morphs=morphs, display_frames=frames if frames is not None else default_frames(PM, len(bones), len(morphs)))


def rich_model(mods, seed=3):
    """材質・テクスチャ・ボーン・材質モーフ・表示枠を一通り使うモデル。"""
    PM = mods.model
    textures = ["textures\\floor.png", "textures\\日本語のテクスチャ.png", "sph\\metal.sph", "toon\\my_toon.bmp"]
    specs = [
        {"faces": 20, "name": "床", "name_e": "floor", "diffuse": (0.8, 0.7, 0.6, 1.0), "specular": (0.1, 0.1, 0.1),
         "shininess": 8.0, "ambient": (0.4, 0.35, 0.3), "texture": 0, "toon_shared": True, "toon": 1,
         "memo": "メモ\r\n改行入り", "double_sided": True, "edge": False},
        {"faces": 12, "name": "ガラス", "diffuse": (0.5, 0.6, 0.9, 0.35), "texture": 1, "sphere": 2, "sphere_mode": 2,
         "toon_shared": False, "toon": 3, "double_sided": False, "ground_shadow": False,
         "self_shadow_map": False, "self_shadow": True, "edge": True, "edge_color": (0.1, 0.2, 0.3, 0.9),
         "edge_size": 2.5},
        {"faces": 8, "name": "単色", "diffuse": (1.0, 0.0, 0.5, 1.0), "texture": -1, "sphere": 3, "sphere_mode": 3,
         "toon_shared": False, "toon": -1, "self_shadow": False},
    ]
    bones = make_bones(PM, 4)
    morphs = make_hide_morphs(PM, 3, 3)
    morphs[1].offsets.append(PM.MaterialMorphOffset(material=-1, operation=1, diffuse=(0.1, 0.2, 0.3, 0.4),
                                                    specular=(0.5, 0.6, 0.7), shininess=1.5, ambient=(0.2, 0.3, 0.4),
                                                    edge_color=(0.9, 0.8, 0.7, 0.6), edge_size=0.25,
                                                    texture_factor=(0.1, 0.1, 0.1, 0.1),
                                                    sphere_factor=(0.2, 0.2, 0.2, 0.2),
                                                    toon_factor=(0.3, 0.3, 0.3, 0.3)))
    morphs[2].panel = 3
    return make_model(mods, seed=seed, n_vertices=30, mat_specs=specs, bones=bones, morphs=morphs,
                      textures=textures, edge_scale=0.75)


# ---------------------------------------------------------------------------
# 比較
# ---------------------------------------------------------------------------

def f32(seq):
    return np.asarray(seq, np.float32)


def same_f(a, b):
    return np.array_equal(f32(a), f32(b))


def diff_model_vs_pf(model, pf):
    """元の PmxModel と、自前 reader の読み戻しの全フィールド比較。"""
    d = []

    def eq(label, a, b):
        if a != b:
            d.append("%s: %r != %r" % (label, a, b))

    def eqf(label, a, b):
        if not same_f(a, b):
            d.append("%s: %s != %s" % (label, list(np.ravel(f32(a)))[:6], list(np.ravel(f32(b)))[:6]))

    for key in ("name", "name_e", "comment", "comment_e"):
        eq(key, getattr(model, key), getattr(pf, key))
    n = model.vertex_count()
    eq("頂点数", n, len(pf.positions))
    if n == len(pf.positions) and n:
        eqf("positions", model.positions, pf.positions)
        eqf("normals", model.normals, pf.normals)
        eqf("uvs", model.uvs, pf.uvs)
        want_bones = np.zeros(n, np.int64) if model.bone_indices is None else np.asarray(model.bone_indices, np.int64)
        if not np.array_equal(want_bones, pf.bone_indices.astype(np.int64)):
            d.append("bone_indices が一致しない")
        eqf("edge_scale", np.full(n, model.edge_scale), pf.edge_scales)
        eq("edge_scale(代表値)", float(np.float32(model.edge_scale)), pf.edge_scale)
        if (pf.weight_types != 0).any():
            d.append("BDEF1 以外の頂点がある")
    want_faces = np.zeros((0, 3), np.int64) if model.faces is None else np.asarray(model.faces, np.int64).reshape(-1, 3)
    if not np.array_equal(want_faces, pf.faces.astype(np.int64)):
        d.append("faces が一致しない（%d 枚 vs %d 枚）" % (len(want_faces), len(pf.faces)))
    eq("textures", list(model.textures), list(pf.textures))

    eq("材質数", len(model.materials), len(pf.materials))
    for i, (a, b) in enumerate(zip(model.materials, pf.materials)):
        for key in ("name", "name_e", "double_sided", "ground_shadow", "self_shadow_map", "self_shadow", "edge",
                    "texture", "sphere", "sphere_mode", "toon_shared", "toon", "memo", "face_count"):
            eq("材質[%d].%s" % (i, key), getattr(a, key), getattr(b, key))
        for key in ("diffuse", "specular", "ambient", "edge_color"):
            eqf("材質[%d].%s" % (i, key), getattr(a, key), getattr(b, key))
        for key in ("shininess", "edge_size"):
            eqf("材質[%d].%s" % (i, key), [getattr(a, key)], [getattr(b, key)])
        eq("材質[%d].index_count" % i, a.face_count * 3, b.index_count)

    eq("ボーン数", len(model.bones), len(pf.bones))
    for i, (a, b) in enumerate(zip(model.bones, pf.bones)):
        for key in ("name", "name_e", "parent", "layer", "rotatable", "movable", "visible", "operable"):
            eq("ボーン[%d].%s" % (i, key), getattr(a, key), getattr(b, key))
        eqf("ボーン[%d].position" % i, a.position, b.position)
        eqf("ボーン[%d].tail_offset" % i, a.tail_offset, b.tail_offset)
        if b.connect_by_bone or b.is_ik or b.grant_rotate or b.grant_move or b.fixed_axis or b.local_x or b.external_key is not None:
            d.append("ボーン[%d] に使っていない機能のフラグが立っている" % i)

    eq("モーフ数", len(model.morphs), len(pf.morphs))
    for i, (a, b) in enumerate(zip(model.morphs, pf.morphs)):
        for key in ("name", "name_e", "panel"):
            eq("モーフ[%d].%s" % (i, key), getattr(a, key), getattr(b, key))
        eq("モーフ[%d].kind" % i, 8, b.kind)
        eq("モーフ[%d].オフセット数" % i, len(a.offsets), len(b.offsets))
        for j, (oa, ob) in enumerate(zip(a.offsets, b.offsets)):
            for key in ("material", "operation"):
                eq("モーフ[%d][%d].%s" % (i, j, key), getattr(oa, key), getattr(ob, key))
            for key in ("diffuse", "specular", "ambient", "edge_color", "texture_factor", "sphere_factor", "toon_factor"):
                eqf("モーフ[%d][%d].%s" % (i, j, key), getattr(oa, key), getattr(ob, key))
            for key in ("shininess", "edge_size"):
                eqf("モーフ[%d][%d].%s" % (i, j, key), [getattr(oa, key)], [getattr(ob, key)])

    eq("表示枠数", len(model.display_frames), len(pf.display_frames))
    for i, (a, b) in enumerate(zip(model.display_frames, pf.display_frames)):
        eq("表示枠[%d].name" % i, a.name, b.name)
        eq("表示枠[%d].name_e" % i, a.name_e, b.name_e)
        eq("表示枠[%d].special" % i, bool(a.special), b.special)
        eq("表示枠[%d].items" % i, [tuple(x) for x in a.items], [tuple(x) for x in b.items])
    if pf.rigid_bodies or pf.joints or pf.soft_bodies:
        d.append("剛体・ジョイント・ソフトボディが読み戻された")
    if pf.trailing_bytes:
        d.append("ファイル末尾に余り %d バイト" % pf.trailing_bytes)
    if pf.warnings:
        d.append("reader の警告: %s" % pf.warnings[:3])
    return d


def expect_index_size(count, signed):
    """仕様の約束（MMD Tools と同じ基準）をテスト側で独立に書いたもの。"""
    if signed:
        return 1 if count < 128 else (2 if count < 32768 else 4)
    return 1 if count < 256 else (2 if count < 65536 else 4)


def diff_model_vs_oracle(mods, model, om, pmx_path):
    """元の PmxModel と、MMD Tools の reader の読み結果の比較（書き出し側の答え合わせ）。"""
    d = []
    texture_file = mods.reader.texture_file

    def eq(label, a, b):
        if a != b:
            d.append("%s: %r != %r" % (label, a, b))

    def eqf(label, a, b):
        if not same_f(a, b):
            d.append("%s: %s != %s" % (label, list(np.ravel(f32(a)))[:6], list(np.ravel(f32(b)))[:6]))

    h = om.header
    eq("version", h.version, 2.0)
    eq("encoding", h.encoding.charset, "utf-16-le")
    eq("additional_uvs", h.additional_uvs, 0)
    eq("vertex_index_size", h.vertex_index_size, expect_index_size(model.vertex_count(), False))
    eq("texture_index_size", h.texture_index_size, expect_index_size(len(model.textures), True))
    eq("material_index_size", h.material_index_size, expect_index_size(len(model.materials), True))
    eq("bone_index_size", h.bone_index_size, expect_index_size(len(model.bones), True))
    eq("morph_index_size", h.morph_index_size, expect_index_size(len(model.morphs), True))
    eq("rigid_index_size", h.rigid_index_size, 1)
    for key in ("name", "name_e", "comment", "comment_e"):
        eq(key, getattr(model, key), getattr(om, key))

    n = model.vertex_count()
    eq("頂点数", n, len(om.vertices))
    if n == len(om.vertices) and n:
        eqf("positions", model.positions, [v.co for v in om.vertices])
        eqf("normals", model.normals, [v.normal for v in om.vertices])
        eqf("uvs", model.uvs, [v.uv for v in om.vertices])
        want = np.zeros(n, np.int64) if model.bone_indices is None else np.asarray(model.bone_indices, np.int64)
        got = np.array([v.weight.bones[0] for v in om.vertices], np.int64)
        if not np.array_equal(want, got):
            d.append("頂点のボーン番号が一致しない")
        if any(v.weight.type != 0 or len(v.weight.bones) != 1 for v in om.vertices):
            d.append("BDEF1 以外の頂点がある")
        eqf("edge_scale", np.full(n, model.edge_scale), [v.edge_scale for v in om.vertices])
    mf = np.zeros((0, 3), np.int64) if model.faces is None else np.asarray(model.faces, np.int64).reshape(-1, 3)
    of = np.array(om.faces, np.int64).reshape(-1, 3)
    # MMD Tools は読み込み時に各面の頂点順を反転する（ファイルの (a,b,c) が (c,b,a) になる）
    if not np.array_equal(mf[:, ::-1], of):
        d.append("面が一致しない（%d 枚 vs %d 枚）" % (len(mf), len(of)))

    eq("テクスチャ数", len(model.textures), len(om.textures))
    for i, (path, ot) in enumerate(zip(model.textures, om.textures)):
        eq("テクスチャ[%d]" % i, texture_file(pmx_path, path), ot.path)

    eq("材質数", len(model.materials), len(om.materials))
    for i, (a, b) in enumerate(zip(model.materials, om.materials)):
        for ka, kb in (("name", "name"), ("name_e", "name_e"), ("double_sided", "is_double_sided"),
                       ("ground_shadow", "enabled_drop_shadow"), ("self_shadow_map", "enabled_self_shadow_map"),
                       ("self_shadow", "enabled_self_shadow"), ("edge", "enabled_toon_edge"),
                       ("texture", "texture"), ("sphere", "sphere_texture"), ("sphere_mode", "sphere_texture_mode"),
                       ("toon_shared", "is_shared_toon_texture"), ("toon", "toon_texture"), ("memo", "comment")):
            eq("材質[%d].%s" % (i, ka), getattr(a, ka), getattr(b, kb))
        for key in ("diffuse", "specular", "ambient", "edge_color"):
            eqf("材質[%d].%s" % (i, key), getattr(a, key), getattr(b, key))
        eqf("材質[%d].shininess" % i, [a.shininess], [b.shininess])
        eqf("材質[%d].edge_size" % i, [a.edge_size], [b.edge_size])
        eq("材質[%d].面インデックス数" % i, a.face_count * 3, b.vertex_count)

    eq("ボーン数", len(model.bones), len(om.bones))
    for i, (a, b) in enumerate(zip(model.bones, om.bones)):
        eq("ボーン[%d].name" % i, a.name, b.name)
        eq("ボーン[%d].name_e" % i, a.name_e, b.name_e)
        eqf("ボーン[%d].position" % i, a.position, b.location)
        eq("ボーン[%d].parent" % i, a.parent, b.parent)
        eq("ボーン[%d].layer" % i, a.layer, b.transform_order)
        if isinstance(b.displayConnection, int):
            d.append("ボーン[%d] の接続先がボーン指定になっている" % i)
        else:
            eqf("ボーン[%d].tail_offset" % i, a.tail_offset, b.displayConnection)
        eq("ボーン[%d].rotatable" % i, a.rotatable, b.isRotatable)
        eq("ボーン[%d].movable" % i, a.movable, b.isMovable)
        eq("ボーン[%d].visible" % i, a.visible, b.visible)
        eq("ボーン[%d].operable" % i, a.operable, b.isControllable)
        if b.isIK or b.hasAdditionalRotate or b.hasAdditionalLocation or b.axis or b.localCoordinate or b.externalTransKey is not None or b.transAfterPhis:
            d.append("ボーン[%d] に使っていない機能のフラグが立っている" % i)

    eq("モーフ数", len(model.morphs), len(om.morphs))
    for i, (a, b) in enumerate(zip(model.morphs, om.morphs)):
        eq("モーフ[%d].name" % i, a.name, b.name)
        eq("モーフ[%d].name_e" % i, a.name_e, b.name_e)
        eq("モーフ[%d].panel" % i, a.panel, b.category)
        eq("モーフ[%d].種類" % i, "MaterialMorph", type(b).__name__)
        eq("モーフ[%d].オフセット数" % i, len(a.offsets), len(b.offsets))
        for j, (oa, ob) in enumerate(zip(a.offsets, b.offsets)):
            eq("モーフ[%d][%d].material" % (i, j), oa.material, ob.index)
            eq("モーフ[%d][%d].operation" % (i, j), oa.operation, ob.offset_type)
            for ka, kb in (("diffuse", "diffuse_offset"), ("specular", "specular_offset"), ("ambient", "ambient_offset"),
                           ("edge_color", "edge_color_offset"), ("texture_factor", "texture_factor"),
                           ("sphere_factor", "sphere_texture_factor"), ("toon_factor", "toon_texture_factor")):
                eqf("モーフ[%d][%d].%s" % (i, j, ka), getattr(oa, ka), getattr(ob, kb))
            eqf("モーフ[%d][%d].shininess" % (i, j), [oa.shininess], [ob.shininess_offset])
            eqf("モーフ[%d][%d].edge_size" % (i, j), [oa.edge_size], [ob.edge_size_offset])

    eq("表示枠数", len(model.display_frames), len(om.display))
    for i, (a, b) in enumerate(zip(model.display_frames, om.display)):
        eq("表示枠[%d].name" % i, a.name, b.name)
        eq("表示枠[%d].name_e" % i, a.name_e, b.name_e)
        eq("表示枠[%d].special" % i, bool(a.special), b.isSpecial)
        eq("表示枠[%d].items" % i, [tuple(x) for x in a.items], [tuple(x) for x in b.data])
    eq("剛体数", 0, len(om.rigids))
    eq("ジョイント数", 0, len(om.joints))
    return d


def diff_vs_oracle(mods, pf, om, pmx_path):
    """自前 reader と MMD Tools の reader の、同じファイルに対する全項目比較（外から来た PMX 用）。"""
    d = []
    texture_file = mods.reader.texture_file

    def eq(label, a, b):
        if a != b:
            d.append("%s: %r != %r" % (label, a, b))

    def eqf(label, a, b):
        if not same_f(a, b):
            d.append("%s: %s != %s" % (label, list(np.ravel(f32(a)))[:6], list(np.ravel(f32(b)))[:6]))

    h, oh = pf.header, om.header
    eq("version", h.version, oh.version)
    eq("encoding", h.charset, oh.encoding.charset)
    eq("additional_uv", h.additional_uv, oh.additional_uvs)
    for key in ("vertex", "texture", "material", "bone", "morph", "rigid"):
        eq(key + "_index_size", getattr(h, key + "_index_size"), getattr(oh, key + "_index_size"))
    for key in ("name", "name_e", "comment", "comment_e"):
        eq(key, getattr(pf, key), getattr(om, key))

    n = len(om.vertices)
    eq("頂点数", len(pf.positions), n)
    if len(pf.positions) == n and n:
        eqf("positions", pf.positions, [v.co for v in om.vertices])
        eqf("normals", pf.normals, [v.normal for v in om.vertices])
        eqf("uvs", pf.uvs, [v.uv for v in om.vertices])
        eqf("edge_scales", pf.edge_scales, [v.edge_scale for v in om.vertices])
        if h.additional_uv:
            eqf("追加UV", pf.extra_uvs, [v.additional_uvs for v in om.vertices])
        types = np.array([v.weight.type for v in om.vertices])
        if not np.array_equal(types, pf.weight_types):
            d.append("重み種別が一致しない")
        else:
            bad = []
            sdef_i = 0
            for i, v in enumerate(om.vertices):
                w = v.weight
                t = w.type
                if t == 0:
                    ok = pf.weight_bones[i, 0] == w.bones[0]
                elif t == 1:
                    ok = (list(pf.weight_bones[i, :2]) == list(w.bones)
                          and same_f([pf.weights[i, 0]], [w.weights[0]])
                          and same_f([pf.weights[i, 1]], [np.float32(1.0) - np.float32(w.weights[0])]))
                elif t == 2:
                    ok = list(pf.weight_bones[i]) == list(w.bones) and same_f(pf.weights[i], w.weights)
                else:
                    ok = (list(pf.weight_bones[i, :2]) == list(w.bones) and same_f([pf.weights[i, 0]], [w.weights.weight])
                          and same_f(pf.sdef_c[i], w.weights.c) and same_f(pf.sdef_r0[i], w.weights.r0)
                          and same_f(pf.sdef_r1[i], w.weights.r1))
                if not ok:
                    bad.append(i)
            if bad:
                d.append("頂点の重みが一致しない（%d 頂点、最初は %d）" % (len(bad), bad[0]))
    of = np.array(om.faces, np.int64).reshape(-1, 3)
    if not np.array_equal(pf.faces.astype(np.int64)[:, ::-1], of):
        d.append("面が一致しない（%d 枚 vs %d 枚）" % (len(pf.faces), len(of)))

    eq("テクスチャ数", len(pf.textures), len(om.textures))
    for i, (p, ot) in enumerate(zip(pf.textures, om.textures)):
        eq("テクスチャ[%d]" % i, texture_file(pmx_path, p), ot.path)

    eq("材質数", len(pf.materials), len(om.materials))
    for i, (a, b) in enumerate(zip(pf.materials, om.materials)):
        for ka, kb in (("name", "name"), ("name_e", "name_e"), ("double_sided", "is_double_sided"),
                       ("ground_shadow", "enabled_drop_shadow"), ("self_shadow_map", "enabled_self_shadow_map"),
                       ("self_shadow", "enabled_self_shadow"), ("edge", "enabled_toon_edge"),
                       ("texture", "texture"), ("sphere", "sphere_texture"), ("sphere_mode", "sphere_texture_mode"),
                       ("toon_shared", "is_shared_toon_texture"), ("toon", "toon_texture"), ("memo", "comment"),
                       ("index_count", "vertex_count")):
            eq("材質[%d].%s" % (i, ka), getattr(a, ka), getattr(b, kb))
        for key in ("diffuse", "specular", "ambient", "edge_color"):
            eqf("材質[%d].%s" % (i, key), getattr(a, key), getattr(b, key))
        eqf("材質[%d].shininess" % i, [a.shininess], [b.shininess])
        eqf("材質[%d].edge_size" % i, [a.edge_size], [b.edge_size])

    eq("ボーン数", len(pf.bones), len(om.bones))
    for i, (a, b) in enumerate(zip(pf.bones, om.bones)):
        L = "ボーン[%d]" % i
        eq(L + ".name", a.name, b.name)
        eq(L + ".name_e", a.name_e, b.name_e)
        eqf(L + ".position", a.position, b.location)
        eq(L + ".parent", a.parent, b.parent)
        eq(L + ".layer", a.layer, b.transform_order)
        if isinstance(b.displayConnection, int):
            eq(L + ".接続先(ボーン)", (a.connect_by_bone, a.tail_bone), (True, b.displayConnection))
        else:
            eq(L + ".接続先(オフセット)", a.connect_by_bone, False)
            eqf(L + ".tail_offset", a.tail_offset, b.displayConnection)
        eq(L + ".rotatable", a.rotatable, b.isRotatable)
        eq(L + ".movable", a.movable, b.isMovable)
        eq(L + ".visible", a.visible, b.visible)
        eq(L + ".operable", a.operable, b.isControllable)
        eq(L + ".IK", a.is_ik, b.isIK)
        eq(L + ".回転付与", a.grant_rotate, b.hasAdditionalRotate)
        eq(L + ".移動付与", a.grant_move, b.hasAdditionalLocation)
        if b.additionalTransform is not None:
            eq(L + ".付与親", a.grant_parent, b.additionalTransform[0])
            eqf(L + ".付与率", [a.grant_rate], [b.additionalTransform[1]])
        eq(L + ".軸固定", a.fixed_axis is not None, b.axis is not None)
        if b.axis is not None and a.fixed_axis is not None:
            eqf(L + ".軸", a.fixed_axis, b.axis)
        eq(L + ".ローカル軸", a.local_x is not None, b.localCoordinate is not None)
        if b.localCoordinate is not None and a.local_x is not None:
            eqf(L + ".ローカルX", a.local_x, b.localCoordinate.x_axis)
            eqf(L + ".ローカルZ", a.local_z, b.localCoordinate.z_axis)
        eq(L + ".物理後", a.after_physics, b.transAfterPhis)
        eq(L + ".外部親", a.external_key, b.externalTransKey)
        if b.isIK:
            eq(L + ".IKターゲット", a.ik_target, b.target)
            eq(L + ".IKループ", a.ik_loop, b.loopCount)
            eqf(L + ".IK制限角", [a.ik_limit_angle], [b.rotationConstraint])
            eq(L + ".IKリンク数", len(a.ik_links), len(b.ik_links))
            for j, (la, lb) in enumerate(zip(a.ik_links, b.ik_links)):
                eq(L + ".IKリンク[%d].bone" % j, la.bone, lb.target)
                eq(L + ".IKリンク[%d].制限あり" % j, la.limit is not None, lb.minimumAngle is not None)
                if la.limit is not None and lb.minimumAngle is not None:
                    eqf(L + ".IKリンク[%d].min" % j, la.limit[0], lb.minimumAngle)
                    eqf(L + ".IKリンク[%d].max" % j, la.limit[1], lb.maximumAngle)

    eq("モーフ数", len(pf.morphs), len(om.morphs))
    for i, (a, b) in enumerate(zip(pf.morphs, om.morphs)):
        L = "モーフ[%d]" % i
        eq(L + ".name", a.name, b.name)
        eq(L + ".name_e", a.name_e, b.name_e)
        eq(L + ".panel", a.panel, b.category)
        eq(L + ".種類", a.kind, b.type_index())
        eq(L + ".個数", a.count, len(b.offsets))
        if a.count != len(b.offsets):
            continue
        k = a.kind
        if k == 8:
            for j, (oa, ob) in enumerate(zip(a.offsets, b.offsets)):
                eq(L + "[%d].material" % j, oa.material, ob.index)
                eq(L + "[%d].operation" % j, oa.operation, ob.offset_type)
                for ka, kb in (("diffuse", "diffuse_offset"), ("specular", "specular_offset"), ("ambient", "ambient_offset"),
                               ("edge_color", "edge_color_offset"), ("texture_factor", "texture_factor"),
                               ("sphere_factor", "sphere_texture_factor"), ("toon_factor", "toon_texture_factor")):
                    eqf(L + "[%d].%s" % (j, ka), getattr(oa, ka), getattr(ob, kb))
                eqf(L + "[%d].shininess" % j, [oa.shininess], [ob.shininess_offset])
                eqf(L + "[%d].edge_size" % j, [oa.edge_size], [ob.edge_size_offset])
        elif a.count:
            dd = a.data
            if k == 1 or 3 <= k <= 7:
                eq(L + ".頂点番号", list(dd["index"]), [o.index for o in b.offsets])
                eqf(L + ".offset", dd["offset"], [o.offset for o in b.offsets])
            elif k == 2:
                eq(L + ".ボーン番号", list(dd["bone"]), [o.index for o in b.offsets])
                eqf(L + ".移動", dd["translation"], [o.location_offset for o in b.offsets])
                rot = [o.rotation_offset for o in b.offsets]       # MMD Tools は全部 0 の回転を (0,0,0,1) にする
                mine = [tuple(r) if any(r) else (0, 0, 0, 1) for r in dd["rotation"]]
                eqf(L + ".回転", mine, rot)
            elif k == 0:
                eq(L + ".グループ番号", list(dd["index"]), [o.morph for o in b.offsets])
                eqf(L + ".率", dd["rate"], [o.factor for o in b.offsets])

    eq("表示枠数", len(pf.display_frames), len(om.display))
    for i, (a, b) in enumerate(zip(pf.display_frames, om.display)):
        eq("表示枠[%d].name" % i, a.name, b.name)
        eq("表示枠[%d].name_e" % i, a.name_e, b.name_e)
        eq("表示枠[%d].special" % i, a.special, b.isSpecial)
        eq("表示枠[%d].items" % i, [tuple(x) for x in a.items], [tuple(x) for x in b.data])

    eq("剛体数", len(pf.rigid_bodies), len(om.rigids))
    for i, (a, b) in enumerate(zip(pf.rigid_bodies, om.rigids)):
        L = "剛体[%d]" % i
        eq(L + ".name", a.name, b.name)
        eq(L + ".name_e", a.name_e, b.name_e)
        eq(L + ".bone", a.bone, -1 if b.bone is None else b.bone)
        eq(L + ".group", a.group, b.collision_group_number)
        eq(L + ".mask", a.mask, b.collision_group_mask)
        eq(L + ".shape", a.shape, b.type)
        eq(L + ".mode", a.mode, b.mode)
        eqf(L + ".size", a.size, b.size)
        eqf(L + ".position", a.position, b.location)
        eqf(L + ".rotation", a.rotation, b.rotation)
        eqf(L + ".物理値", [a.mass, a.move_damping, a.rotate_damping, a.repulsion, a.friction],
            [b.mass, b.velocity_attenuation, b.rotation_attenuation, b.bounce, b.friction])
    eq("ジョイント数", len(pf.joints), len(om.joints))
    for i, (a, b) in enumerate(zip(pf.joints, om.joints)):
        L = "ジョイント[%d]" % i
        eq(L + ".name", a.name, b.name)
        eq(L + ".name_e", a.name_e, b.name_e)
        eq(L + ".kind", a.kind, b.mode)
        eq(L + ".rigid_a", a.rigid_a, -1 if b.src_rigid is None else b.src_rigid)
        eq(L + ".rigid_b", a.rigid_b, -1 if b.dest_rigid is None else b.dest_rigid)
        for ka, kb in (("position", "location"), ("rotation", "rotation"), ("move_min", "minimum_location"),
                       ("move_max", "maximum_location"), ("rotate_min", "minimum_rotation"),
                       ("rotate_max", "maximum_rotation"), ("spring_move", "spring_constant"),
                       ("spring_rotate", "spring_rotation_constant")):
            eqf(L + "." + ka, getattr(a, ka), getattr(b, kb))
    return d


# ---------------------------------------------------------------------------
# 書いて読むための共通処理
# ---------------------------------------------------------------------------

def write_and_check(ctx, model, name, *, profile=True, textures_exist=False):
    """model を書き、(a)自前reader (b)MMD Tools reader (d)ヘッダ・validate を一通り確認する。"""
    mods = ctx.mods
    path = ctx.path("roundtrip", name + ".pmx")
    info = mods.writer.save(path, model)
    pf = mods.reader.load(path)
    problems = ["自前reader: " + x for x in diff_model_vs_pf(model, pf)]
    om = ctx.oracle.load(path)
    problems += ["MMD Tools: " + x for x in diff_model_vs_oracle(mods, model, om, path)]
    problems += ["ヘッダ: " + x for x in check_header_bytes(path, model)]
    v = mods.reader.validate(path, stage2pmx=profile, check_textures=textures_exist)
    problems += ["validate: " + x for x in v]
    need_empty(problems, "%s の読み戻しに差がある" % name)
    return info, path


def check_header_bytes(path, model):
    """(d) ヘッダのバイト列を直接読んで確認する。"""
    with open(path, "rb") as fh:
        head = fh.read(17)
    d = []
    if head[:4] != b"PMX ":
        d.append("シグネチャが %r" % head[:4])
    if head[4:8] != struct.pack("<f", 2.0) or head[4:8] != b"\x00\x00\x00\x40":
        d.append("バージョンのバイトが %r（2.0 は 00 00 00 40）" % head[4:8])
    if head[8] != 8:
        d.append("グローバル設定のバイト数が %d" % head[8])
    enc, add_uv, vtx, tex, mat, bone, morph, rigid = head[9:17]
    want = (0, 0, expect_index_size(model.vertex_count(), False), expect_index_size(len(model.textures), True),
            expect_index_size(len(model.materials), True), expect_index_size(len(model.bones), True),
            expect_index_size(len(model.morphs), True), 1)
    if (enc, add_uv, vtx, tex, mat, bone, morph, rigid) != want:
        d.append("グローバル設定 %r が期待 %r と違う" % ((enc, add_uv, vtx, tex, mat, bone, morph, rigid), want))
    return d


# ---------------------------------------------------------------------------
# (a)(b)(d) ケース: 書いて読み戻す
# ---------------------------------------------------------------------------

@case("static_no_mmd_tools_dependency")
def t_static_independence(ctx):
    """writer/reader/model が bpy・mmd_tools を import していないこと（ソースを解析して確認）。"""
    bad = []
    for fname in ("pmx_writer.py", "pmx_reader.py", "pmx_model.py"):
        with open(os.path.join(ADDON_DIR, fname), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for nm in names:
                if nm.split(".")[0] in ("bpy", "mmd_tools", "bmesh", "mathutils", "opencc"):
                    bad.append("%s が %s を import している" % (fname, nm))
    need_empty(bad, "依存してはいけないモジュールを import している")


@case("roundtrip_minimal_empty")
def t_minimal(ctx):
    PM = ctx.mods.model
    # 頂点も面も材質もボーンも無い（表示枠 Root/表情 だけ）
    empty = PM.PmxModel(name="空", display_frames=default_frames(PM, 0, 0))
    write_and_check(ctx, empty, "empty_no_bones")
    # ボーン 1 本だけ
    one = make_model(ctx.mods, n_vertices=0, mat_specs=[], bones=make_bones(PM, 1), name="ボーンだけ")
    write_and_check(ctx, one, "one_bone_no_geometry")
    # 三角形 1 枚
    tri = make_model(ctx.mods, n_vertices=3, mat_specs=[{"faces": 1}], bones=make_bones(PM, 1), name="三角形1枚")
    write_and_check(ctx, tri, "single_triangle")


@case("roundtrip_multi_material")
def t_multi_material(ctx):
    specs = [{"faces": 10 + i, "name": "mat_%02d" % i, "diffuse": (i / 10.0, 0.5, 1.0 - i / 10.0, 1.0 if i % 3 else 0.5),
              "edge": bool(i % 2), "double_sided": bool(i % 3), "ground_shadow": bool(i % 2),
              "self_shadow_map": bool(i % 4), "self_shadow": bool(i % 5), "shininess": float(i)} for i in range(12)]
    model = make_model(ctx.mods, seed=7, n_vertices=60, mat_specs=specs, name="多材質")
    write_and_check(ctx, model, "multi_material")


@case("roundtrip_textures_and_materials_full")
def t_rich(ctx):
    model = rich_model(ctx.mods)
    write_and_check(ctx, model, "rich")


@case("roundtrip_bones_morphs_frames")
def t_bones_morphs(ctx):
    PM = ctx.mods.model
    bones = make_bones(PM, 9)
    morphs = make_hide_morphs(PM, 6, 4)
    frames = default_frames(PM, 9, 6)
    frames[2].items = [(0, i) for i in range(1, 5)]
    frames.append(PM.DisplayFrame("その他", "Other", False, [(0, i) for i in range(5, 9)]))
    model = make_model(ctx.mods, seed=11, n_vertices=50,
                       mat_specs=[{"faces": 8}, {"faces": 9}, {"faces": 7}, {"faces": 6}], bones=bones,
                       morphs=morphs, frames=frames, name="ボーンとモーフ")
    write_and_check(ctx, model, "bones_morphs_frames")


@case("roundtrip_japanese_and_unicode_names")
def t_names(ctx):
    PM = ctx.mods.model
    bones = [PM.Bone(name="全ての親", name_e="Root"),
             PM.Bone(name="ＡＢＣＤＥＦＧ", name_e="fullwidth", parent=0),     # cp932 で 14 バイト
             PM.Bone(name="パーツ１２３abc", name_e="15bytes", parent=0),   # cp932 で 15 バイトちょうど
             PM.Bone(name="ｶﾀｶﾅ半角_abc", name_e="halfwidth", parent=0)]
    morphs = [PM.Morph(name="非表示_パーツ１", name_e="hide", offsets=[PM.MaterialMorphOffset(material=0)])]
    model = make_model(ctx.mods, seed=5, n_vertices=12, mat_specs=[{"faces": 12, "name": "石畳🪨の床", "name_e": "Stone floor"}],
                       bones=bones, morphs=morphs, name="ステージ🎪（日本語）", name_e="Stage 🎪",
                       comment="1行目\r\n2行目 \U0001F600\r\n3行目", comment_e="line1\nline2",
                       textures=["tex\\壁紙🖼.png"])
    model.materials[0].texture = 0
    write_and_check(ctx, model, "japanese_names")


@case("roundtrip_vertex_count_boundaries")
def t_vertex_boundaries(ctx):
    sizes = {}
    for n in (3, 254, 255, 256, 257, 65534, 65535, 65536, 65537):
        model = make_model(ctx.mods, seed=n, n_vertices=n, mat_specs=[{"faces": n}], name="頂点%d" % n)
        info, _ = write_and_check(ctx, model, "vertices_%d" % n)
        got = info.index_sizes["vertex"]
        need(got == expect_index_size(n, False), "頂点 %d 個で頂点インデックスが %d バイト" % (n, got))
        sizes[n] = got
    need(sizes[255] == 1 and sizes[256] == 2 and sizes[65535] == 2 and sizes[65536] == 4,
         "境界の期待（255→1, 256→2, 65535→2, 65536→4）に合わない: %r" % sizes)
    return {"vertex_index_size": sizes}


@case("roundtrip_other_index_size_boundaries")
def t_other_boundaries(ctx):
    PM = ctx.mods.model
    out = {}
    for kind in ("texture", "material", "bone", "morph"):
        for count in ((126, 127, 128, 129) if ctx.quick else (126, 127, 128, 129, 32767, 32768)):
            if kind == "texture":
                textures = ["t\\%d.png" % i for i in range(count)]
                mats = [{"faces": 4, "texture": i % count} for i in range(1)]
                model = make_model(ctx.mods, seed=count, n_vertices=6, mat_specs=mats, textures=textures)
                # 全テクスチャを使うように、材質を 1 枚ずつ増やすと重いので、未使用は警告でよい
            elif kind == "material":
                specs = [{"faces": 1} for _ in range(count)]
                model = make_model(ctx.mods, seed=count, n_vertices=count + 2, mat_specs=specs)
            elif kind == "bone":
                bones = make_bones(PM, count)
                model = make_model(ctx.mods, seed=count, n_vertices=6, mat_specs=[{"faces": 6}], bones=bones)
            else:
                morphs = [PM.Morph(name="m%d" % i, offsets=[PM.MaterialMorphOffset(material=0)]) for i in range(count)]
                model = make_model(ctx.mods, seed=count, n_vertices=6, mat_specs=[{"faces": 6}], morphs=morphs)
            info, _ = write_and_check_loose(ctx, model, "idx_%s_%d" % (kind, count))
            got = info.index_sizes[kind]
            need(got == expect_index_size(count, True), "%s %d 個でインデックスが %d バイト" % (kind, count, got))
            out["%s_%d" % (kind, count)] = got
    return {"index_sizes": out}


def write_and_check_loose(ctx, model, name):
    """テクスチャ未使用などの警告があってよいケース用（validate は generic 設定、テクスチャ実在は見ない）。"""
    mods = ctx.mods
    path = ctx.path("roundtrip", name + ".pmx")
    info = mods.writer.save(path, model)
    pf = mods.reader.load(path)
    problems = ["自前reader: " + x for x in diff_model_vs_pf(model, pf)]
    om = ctx.oracle.load(path)
    problems += ["MMD Tools: " + x for x in diff_model_vs_oracle(mods, model, om, path)]
    problems += ["ヘッダ: " + x for x in check_header_bytes(path, model)]
    problems += ["validate: " + x for x in mods.reader.validate(path, stage2pmx=False, check_textures=False)]
    need_empty(problems, "%s の読み戻しに差がある" % name)
    return info, path


@case("roundtrip_float_extremes_and_edge_scale")
def t_floats(ctx):
    PM = ctx.mods.model
    model = make_model(ctx.mods, seed=2, n_vertices=8, mat_specs=[{"faces": 8}], bones=make_bones(PM, 2), edge_scale=2.5)
    model.positions[0] = (1e30, -1e30, 1e-30)
    model.positions[1] = (0.0, -0.0, 3.4e38)
    model.uvs[0] = (-5.5, 123.25)
    model.materials[0].shininess = 1e-12
    model.materials[0].diffuse = (0.1, 0.2, 0.30000001, 0.999999)
    write_and_check(ctx, model, "float_extremes")


@case("roundtrip_float64_and_int64_inputs")
def t_dtypes(ctx):
    """build 側が float64 / int64 の配列を渡してきても、同じ値で書ける。"""
    PM = ctx.mods.model
    model = make_model(ctx.mods, seed=4, n_vertices=30, mat_specs=[{"faces": 30}], bones=make_bones(PM, 3))
    model.positions = model.positions.astype(np.float64)
    model.normals = model.normals.astype(np.float64)
    model.uvs = model.uvs.astype(np.float64)
    model.faces = model.faces.astype(np.int64)
    model.bone_indices = model.bone_indices.astype(np.int64)
    write_and_check(ctx, model, "float64_int64")
    # bone_indices=None は全頂点をボーン 0 に付ける
    model.bone_indices = None
    path = ctx.path("roundtrip", "bone_indices_none.pmx")
    ctx.mods.writer.save(path, model)
    pf = ctx.mods.reader.load(path)
    need((pf.bone_indices == 0).all(), "bone_indices=None のとき全頂点が bone 0 になっていない")


@case("header_bytes_direct")
def t_header(ctx):
    """(d) ヘッダのバイト列を、writer が書いたファイルで直接確認する（読み戻しは使わない）。"""
    model = make_model(ctx.mods, seed=1, n_vertices=300, mat_specs=[{"faces": 300}], textures=["a.png"], name="ヘッダ確認")
    path = ctx.path("header", "h.pmx")
    ctx.mods.writer.save(path, model)
    raw = read_bytes(path)
    need(raw[:4] == b"PMX ", "先頭が 'PMX ' でない: %r" % raw[:4])
    need(raw[4:8] == b"\x00\x00\x00\x40", "バージョンが 2.0（00 00 00 40）でない: %r" % raw[4:8])
    need(raw[8] == 8, "グローバル設定の個数が 8 でない")
    need(raw[9] == 0, "文字コードが UTF-16LE(0) でない")
    need(raw[10] == 0, "追加UV数が 0 でない")
    need(raw[11] == 2, "頂点 300 個なのに頂点インデックスが %d バイト" % raw[11])
    need(raw[12:17] == bytes([1, 1, 1, 1, 1]), "ほかのインデックスサイズが違う: %r" % list(raw[12:17]))
    # モデル名は UTF-16LE で、長さ(バイト数)付き
    name_len = struct.unpack("<i", raw[17:21])[0]
    need(raw[21:21 + name_len].decode("utf-16-le") == "ヘッダ確認", "モデル名が読めない")
    # 最後の 8 バイトは「剛体 0 個・ジョイント 0 個」
    need(raw[-8:] == b"\x00" * 8, "末尾が剛体0個・ジョイント0個になっていない")


# ---------------------------------------------------------------------------
# (e) 性能
# ---------------------------------------------------------------------------

@case("perf_1m_vertices_2m_triangles")
def t_perf(ctx):
    mods = ctx.mods
    PM = mods.model
    n, m = 1_000_000, 2_000_000
    rng = np.random.default_rng(0)
    positions = rng.standard_normal((n, 3), dtype=np.float32)
    normals = rng.standard_normal((n, 3), dtype=np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    uvs = rng.random((n, 2), dtype=np.float32)
    faces = ((np.arange(m, dtype=np.int64)[:, None] + np.array([0, 1, 2])) % n).astype(np.int32)
    parts = 5
    bones = make_bones(PM, parts + 1)
    bone_indices = rng.integers(0, parts + 1, n).astype(np.int32)
    per = m // 4
    specs = [{"faces": per}, {"faces": per}, {"faces": per}, {"faces": m - 3 * per}]
    model = PM.PmxModel(name="巨大ステージ", positions=positions, normals=normals, uvs=uvs, bone_indices=bone_indices,
                        faces=faces, materials=make_materials(PM, specs), bones=bones,
                        display_frames=default_frames(PM, len(bones), 0))
    path = ctx.path("perf", "big.pmx")
    t0 = time.perf_counter()
    info = mods.writer.save(path, model)
    t_write = time.perf_counter() - t0
    t0 = time.perf_counter()
    pf = mods.reader.load(path)
    t_read = time.perf_counter() - t0
    t0 = time.perf_counter()
    problems = mods.reader.validate(path, stage2pmx=True, check_textures=False)
    t_validate = time.perf_counter() - t0
    need(np.array_equal(pf.positions, positions) and np.array_equal(pf.normals, normals) and np.array_equal(pf.uvs, uvs),
         "100万頂点の読み戻しが一致しない")
    need(np.array_equal(pf.faces, faces), "200万三角形の読み戻しが一致しない")
    need(np.array_equal(pf.bone_indices, bone_indices), "ボーン番号の読み戻しが一致しない")
    need_empty(problems, "大きなモデルの validate")
    need(info.index_sizes["vertex"] == 4, "100万頂点なのに頂点インデックスが 4 バイトでない")
    ctx.perf["write_1m_vertices_2m_faces_sec"] = round(t_write, 3)
    ctx.perf["read_1m_vertices_2m_faces_sec"] = round(t_read, 3)
    ctx.perf["validate_1m_vertices_2m_faces_sec"] = round(t_validate, 3)
    ctx.perf["file_size_mb"] = round(info.size_bytes / 1e6, 1)
    # build 側が float64 / int64 の配列を渡してきた場合（変換のコストが乗る）
    model64 = PM.PmxModel(name="巨大ステージ64", positions=positions.astype(np.float64), normals=normals.astype(np.float64),
                          uvs=uvs.astype(np.float64), bone_indices=bone_indices.astype(np.int64), faces=faces.astype(np.int64),
                          materials=make_materials(PM, specs), bones=bones, display_frames=default_frames(PM, len(bones), 0))
    path64 = ctx.path("perf", "big64.pmx")
    t0 = time.perf_counter()
    mods.writer.save(path64, model64)
    ctx.perf["write_float64_int64_inputs_sec"] = round(time.perf_counter() - t0, 3)
    os.remove(path64)
    need(t_write < 10.0, "100万頂点・200万三角形の書き出しに %.1f 秒かかった（目標は数秒、上限 10 秒）" % t_write)
    os.remove(path)
    return dict(ctx.perf)


# ---------------------------------------------------------------------------
# 書く前の検査（わざと壊す）
# ---------------------------------------------------------------------------

def expect_bad(ctx, model, keyword, label, strict=False):
    path = ctx.path("negative", "should_not_exist.pmx")
    if os.path.exists(path):
        os.remove(path)
    try:
        ctx.mods.writer.save(path, model, strict=strict)
    except ValueError as exc:
        msg = str(exc)
        need(keyword in msg, "%s: エラー文に「%s」が無い: %s" % (label, keyword, msg[:300]))
        need(not os.path.exists(path), "%s: エラーなのにファイルができた" % label)
        leftovers = [f for f in os.listdir(os.path.dirname(path)) if ".tmp" in f]
        need(not leftovers, "%s: 一時ファイルが残った: %r" % (label, leftovers))
        need(any(ord(ch) > 127 for ch in msg), "%s: エラー文が日本語でない" % label)
        return msg
    raise AssertionError("%s: ValueError が出なかった" % label)


def fresh(ctx, **kw):
    PM = ctx.mods.model
    params = dict(seed=1, n_vertices=12, mat_specs=[{"faces": 12}], bones=make_bones(PM, 3))
    params.update(kw)
    return make_model(ctx.mods, **params)


@case("writer_rejects_inconsistent_models")
def t_reject(ctx):
    PM = ctx.mods.model
    # 基準のモデルは書ける
    ctx.mods.writer.save(ctx.path("negative", "ok.pmx"), fresh(ctx))

    m = fresh(ctx)
    m.faces[3, 1] = 12
    expect_bad(ctx, m, "範囲外", "面の頂点番号が頂点数以上")
    m = fresh(ctx)
    m.faces[0, 0] = -1
    expect_bad(ctx, m, "範囲外", "面の頂点番号が負")
    m = fresh(ctx)
    m.materials[0].face_count = 11
    expect_bad(ctx, m, "一致しません", "face_count 合計が面数と違う")
    m = fresh(ctx)
    m.materials[0].texture = 0
    expect_bad(ctx, m, "範囲外", "テクスチャ番号が範囲外")
    m = fresh(ctx, textures=["a.png"])
    m.materials[0].sphere = 5
    expect_bad(ctx, m, "範囲外", "スフィア番号が範囲外")
    m = fresh(ctx)
    m.materials[0].toon = 10
    expect_bad(ctx, m, "共有トゥーン", "共有トゥーン番号が 10")
    m = fresh(ctx)
    m.materials[0].sphere_mode = 4
    expect_bad(ctx, m, "sphere_mode", "スフィアモードが 4")
    m = fresh(ctx)
    m.display_frames = []
    expect_bad(ctx, m, "表示枠", "表示枠が無い")
    m = fresh(ctx)
    m.display_frames = m.display_frames[1:]
    expect_bad(ctx, m, "Root", "Root が無い")
    m = fresh(ctx)
    m.display_frames[1].name = "表情2"
    expect_bad(ctx, m, "表情", "表情 の名前が違う")
    m = fresh(ctx)
    m.display_frames[0].items = []
    expect_bad(ctx, m, "ボーン0", "Root にボーン0が無い")
    m = fresh(ctx)
    m.display_frames[2].special = True
    expect_bad(ctx, m, "special", "3つ目の枠が special")
    m = fresh(ctx)
    m.display_frames[2].items.append((0, 99))
    expect_bad(ctx, m, "範囲外", "表示枠のボーン番号が範囲外")
    m = fresh(ctx)
    m.display_frames[2].items.append((2, 0))
    expect_bad(ctx, m, "種別", "表示枠の項目種別が不正")
    m = fresh(ctx)
    m.bones[2].name = m.bones[1].name
    expect_bad(ctx, m, "重複", "ボーン名の重複")
    m = fresh(ctx)
    m.bones[1].name = "あいうえおかきく"            # cp932 で 16 バイト
    expect_bad(ctx, m, "バイト", "ボーン名が 16 バイト")
    m = fresh(ctx)
    m.bones[1].name = ""
    expect_bad(ctx, m, "空", "ボーン名が空")
    m = fresh(ctx)
    m.bones[1].name = "a😀"
    m.bones[2].name = "a🪨"                          # どちらも cp932 では "a?" になり区別できない
    expect_bad(ctx, m, "cp932", "cp932 にすると同名になるボーン名")
    m = fresh(ctx, morphs=make_hide_morphs(PM, 2, 1))
    m.morphs[1].name = m.morphs[0].name
    expect_bad(ctx, m, "重複", "モーフ名の重複")
    m = fresh(ctx, morphs=make_hide_morphs(PM, 1, 1))
    m.morphs[0].name = "非表示非表示非表示非表示"
    expect_bad(ctx, m, "バイト", "モーフ名が長すぎる")
    m = fresh(ctx, morphs=make_hide_morphs(PM, 1, 1))
    m.morphs[0].offsets[0].material = 3
    expect_bad(ctx, m, "範囲外", "モーフの材質番号が範囲外")
    m = fresh(ctx, morphs=make_hide_morphs(PM, 1, 1))
    m.morphs[0].panel = 5
    expect_bad(ctx, m, "panel", "モーフの panel が 5")
    m = fresh(ctx)
    m.positions[2, 1] = np.nan
    expect_bad(ctx, m, "NaN", "頂点座標に NaN")
    m = fresh(ctx)
    m.normals[0, 0] = np.inf
    expect_bad(ctx, m, "NaN", "法線に Inf")
    m = fresh(ctx)
    m.bone_indices[0] = 3
    expect_bad(ctx, m, "範囲外", "頂点のボーン番号が範囲外")
    m = fresh(ctx)
    m.bones[1].parent = 2
    m.bones[2].parent = 1
    expect_bad(ctx, m, "輪", "ボーンの親子が輪")
    m = fresh(ctx)
    m.bones[1].parent = 1
    expect_bad(ctx, m, "自分自身", "ボーンが自分自身を親にしている")
    m = fresh(ctx)
    m.bones = []
    m.bone_indices = np.zeros(12, np.int32)
    m.display_frames = default_frames(PM, 0, 0)
    expect_bad(ctx, m, "ボーンが 1 本もない", "頂点はあるがボーンが無い")
    m = fresh(ctx, textures=["C:\\tex\\a.png"])
    m.materials[0].texture = 0
    expect_bad(ctx, m, "絶対パス", "テクスチャが絶対パス")
    m = fresh(ctx, textures=["tex/a.png"])
    m.materials[0].texture = 0
    expect_bad(ctx, m, "'/'", "テクスチャの区切りが /")
    m = fresh(ctx, textures=["tex\\a?.png"])
    m.materials[0].texture = 0
    expect_bad(ctx, m, "使えない文字", "テクスチャ名に ? がある")
    m = fresh(ctx)
    m.faces = m.faces.astype(np.float32)
    expect_bad(ctx, m, "整数", "faces が float")
    m = fresh(ctx)
    m.normals = None
    expect_bad(ctx, m, "normals", "normals が無い")
    m = fresh(ctx)
    m.uvs = m.uvs[:5]
    expect_bad(ctx, m, "一致しません", "uvs の行数が違う")
    m = fresh(ctx)
    m.name = "壊れた\ud800名前"
    expect_bad(ctx, m, "サロゲート", "単独サロゲートの名前")
    m = fresh(ctx)
    m.materials[0].diffuse = (1.0, 1.0, float("nan"), 1.0)
    expect_bad(ctx, m, "diffuse", "材質の diffuse が NaN")
    m = fresh(ctx)
    m.faces = np.zeros((12, 3), np.int32)
    m.materials = []
    expect_bad(ctx, m, "材質が 1 つもありません", "面があるのに材質が無い")


@case("writer_warnings_and_strict")
def t_warnings(ctx):
    PM = ctx.mods.model
    w = ctx.mods.writer
    # ボーン・モーフが表示枠に未登録 → 警告（書ける）。strict=True ならエラー
    m = fresh(ctx, morphs=make_hide_morphs(PM, 2, 1))
    m.display_frames[1].items = [(1, 0)]
    m.display_frames[2].items = [(0, 1)]
    errs, warns = w.check_model(m)
    need(not errs, "エラーが出た: %s" % errs)
    need(any("モーフ[1]" in x and "表示枠" in x for x in warns), "未登録モーフの警告が無い: %s" % warns)
    need(any("ボーン[2]" in x and "表示枠" in x for x in warns), "未登録ボーンの警告が無い: %s" % warns)
    info = w.save(ctx.path("negative", "warn_ok.pmx"), m)
    need(info.warnings == warns, "save の戻り値の warnings が check_model と違う")
    expect_bad(ctx, m, "表示枠", "strict で警告がエラーになる", strict=True)
    # 未使用の頂点・テクスチャ・つぶれた面
    m = fresh(ctx, textures=["x.png"])
    m.faces[0] = (1, 1, 2)
    m.positions = np.vstack([m.positions, np.zeros((1, 3), np.float32)])
    m.normals = np.vstack([m.normals, np.array([[0, 0, 1]], np.float32)])
    m.uvs = np.vstack([m.uvs, np.zeros((1, 2), np.float32)])
    m.bone_indices = np.append(m.bone_indices, 0).astype(np.int32)
    errs, warns = w.check_model(m)
    need(not errs, "エラーが出た: %s" % errs)
    for key in ("使われていない頂点", "使われていないテクスチャ", "つぶれた"):
        need(any(key in x for x in warns), "「%s」の警告が無い: %s" % (key, warns))
    # cp932 に直せない文字は警告
    m = fresh(ctx)
    m.bones[1].name = "a😀"
    errs, warns = w.check_model(m)
    need(not errs and any("cp932" in x for x in warns), "cp932 の警告が無い: %s %s" % (errs, warns))


@case("writer_failure_leaves_no_partial_file")
def t_atomic(ctx):
    """書き込み中に例外が出ても、壊れたファイルを残さない（既存ファイルも壊さない）。"""
    path = ctx.path("negative", "atomic.pmx")
    good = fresh(ctx)
    ctx.mods.writer.save(path, good)
    before = read_bytes(path)
    bad = fresh(ctx)
    bad.materials[0].memo = None          # 検査では見つかるが、検査を素通りさせて書き込み中に落とす
    try:
        ctx.mods.writer.save(path, bad)
    except ValueError:
        pass
    else:
        raise AssertionError("memo=None で ValueError にならなかった")
    need(read_bytes(path) == before, "失敗したのに既存ファイルが変わった")
    # 検査を通ったあとの書き込み失敗: 書き込み用の chunk 生成を壊して確認
    w = ctx.mods.writer
    original = w._iter_chunks

    def broken(model, prep, sizes):
        yield b"PMX "
        raise RuntimeError("テスト用の失敗")

    w._iter_chunks = broken
    try:
        try:
            w.save(path, good)
        except RuntimeError:
            pass
        else:
            raise AssertionError("RuntimeError が伝わらなかった")
    finally:
        w._iter_chunks = original
    need(read_bytes(path) == before, "書き込み失敗で既存ファイルが壊れた")
    leftovers = [f for f in os.listdir(os.path.dirname(path)) if ".tmp" in f]
    need(not leftovers, "一時ファイルが残った: %r" % leftovers)


@case("name_utilities")
def t_names_util(ctx):
    w = ctx.mods.writer
    alloc = w.NameAllocator()
    names = ["全ての親", "全ての親", "全ての親", "", "😀😀", "ＡＢＣＤＥＦＧＨＩ", "ＡＢＣＤＥＦＧＨＩ", "abc\x01def", "tab\tname"]
    out = [alloc.alloc(n) for n in names]
    encoded = [w.mmd_name_bytes(n) for n in out]
    need(len(set(encoded)) == len(out), "重複した名前が払い出された: %r" % out)
    need(all(len(e) <= 15 for e in encoded), "15 バイトを超えた名前がある: %r" % out)
    need(all(w._cp932_ok(n) for n in out), "cp932 にできない文字が残った: %r" % out)
    need(out[1] != out[0] and out[1].startswith("全ての親"), "重複の連番付けがおかしい: %r" % out)
    need(w.sanitize_mmd_name("あ" * 20) == "あ" * 7, "切り詰めがおかしい（7 文字 14 バイトのはず）")
    need(w.sanitize_mmd_name("a" * 20) == "a" * 15, "半角の切り詰めがおかしい")
    # 払い出した名前は writer の検査を通る
    PM = ctx.mods.model
    m = fresh(ctx)
    for i, b in enumerate(m.bones):
        b.name = alloc.alloc("同じ名前その%d" % 0)
    errs, _ = w.check_model(m)
    need(not errs, "NameAllocator の名前なのにエラー: %s" % errs)
    # index_size の境界（符号なし/符号付き）
    for count, signed, want in ((0, False, 1), (255, False, 1), (256, False, 2), (65535, False, 2), (65536, False, 4),
                                (0, True, 1), (127, True, 1), (128, True, 2), (32767, True, 2), (32768, True, 4)):
        need(w.index_size(count, signed) == want, "index_size(%d, %s) = %d（期待 %d）" % (count, signed, w.index_size(count, signed), want))
    # MMD Tools の Header と同じ判定になること
    pm = ctx.oracle
    for count in (0, 1, 127, 128, 255, 256, 32767, 32768, 65535, 65536, 70000):
        for signed in (False, True):
            ref = pm.Header._Header__getIndexSize(count, signed)
            need(w.index_size(count, signed) == ref, "MMD Tools の判定と違う: count=%d signed=%s" % (count, signed))


def oracle_from_model(pmx, model):
    """PmxModel と同じ内容の MMD Tools の Model を作る（MMD Tools 自身の writer に書かせて、バイト列を比べるため）。"""
    m = pmx.Model()
    m.name, m.name_e, m.comment, m.comment_e = model.name, model.name_e, model.comment, model.comment_e
    pos = np.zeros((0, 3), np.float32) if model.positions is None else np.asarray(model.positions, np.float32).reshape(-1, 3)
    nrm = np.zeros((0, 3), np.float32) if model.normals is None else np.asarray(model.normals, np.float32).reshape(-1, 3)
    uv = np.zeros((0, 2), np.float32) if model.uvs is None else np.asarray(model.uvs, np.float32).reshape(-1, 2)
    bone = np.zeros(len(pos), np.int64) if model.bone_indices is None else np.asarray(model.bone_indices, np.int64)
    for i in range(len(pos)):
        v = pmx.Vertex()
        v.co = tuple(float(x) for x in pos[i])
        v.normal = tuple(float(x) for x in nrm[i])
        v.uv = tuple(float(x) for x in uv[i])
        v.weight = pmx.BoneWeight()
        v.weight.type, v.weight.bones, v.weight.weights = v.weight.BDEF1, [int(bone[i])], []
        v.edge_scale = float(model.edge_scale)
        m.vertices.append(v)
    faces = np.zeros((0, 3), np.int64) if model.faces is None else np.asarray(model.faces, np.int64).reshape(-1, 3)
    m.faces = [(int(c), int(b), int(a)) for a, b, c in faces]       # MMD Tools は保存時に (c,b,a) を (a,b,c) の順で書く
    for path in model.textures:
        t = pmx.Texture()
        t.path = path
        m.textures.append(t)
    for src in model.materials:
        mat = pmx.Material()
        mat.name, mat.name_e = src.name, src.name_e
        mat.diffuse, mat.specular, mat.shininess, mat.ambient = tuple(src.diffuse), tuple(src.specular), src.shininess, tuple(src.ambient)
        mat.is_double_sided, mat.enabled_drop_shadow = src.double_sided, src.ground_shadow
        mat.enabled_self_shadow_map, mat.enabled_self_shadow, mat.enabled_toon_edge = src.self_shadow_map, src.self_shadow, src.edge
        mat.edge_color, mat.edge_size = tuple(src.edge_color), src.edge_size
        mat.texture, mat.sphere_texture, mat.sphere_texture_mode = src.texture, src.sphere, src.sphere_mode
        mat.is_shared_toon_texture, mat.toon_texture = src.toon_shared, src.toon
        mat.comment, mat.vertex_count = src.memo, src.face_count * 3
        m.materials.append(mat)
    for src in model.bones:
        b = pmx.Bone()
        b.name, b.name_e, b.location, b.parent = src.name, src.name_e, tuple(src.position), src.parent
        b.transform_order, b.displayConnection = src.layer, tuple(src.tail_offset)
        b.isRotatable, b.isMovable, b.visible, b.isControllable = src.rotatable, src.movable, src.visible, src.operable
        m.bones.append(b)
    for src in model.morphs:
        mo = pmx.MaterialMorph(src.name, src.name_e, src.panel)
        for so in src.offsets:
            o = pmx.MaterialMorphOffset()
            o.index, o.offset_type = so.material, so.operation
            o.diffuse_offset, o.specular_offset, o.shininess_offset = tuple(so.diffuse), tuple(so.specular), so.shininess
            o.ambient_offset, o.edge_color_offset, o.edge_size_offset = tuple(so.ambient), tuple(so.edge_color), so.edge_size
            o.texture_factor, o.sphere_texture_factor, o.toon_texture_factor = tuple(so.texture_factor), tuple(so.sphere_factor), tuple(so.toon_factor)
            mo.offsets.append(o)
        m.morphs.append(mo)
    m.display = []
    for src in model.display_frames:
        d = pmx.Display()
        d.name, d.name_e, d.isSpecial, d.data = src.name, src.name_e, bool(src.special), [tuple(x) for x in src.items]
        m.display.append(d)
    return m


@case("writer_bytes_identical_to_mmd_tools_writer")
def t_identical(ctx):
    """同じ内容を MMD Tools 自身の writer に書かせたファイルと、バイト単位で一致する
    （= MMD Tools が MMD 向けに書くのと同じ並びで書けている）。"""
    mods = ctx.mods
    PM = mods.model
    models = [
        ("empty", PM.PmxModel(name="空", display_frames=default_frames(PM, 0, 0))),
        ("triangle", make_model(mods, n_vertices=3, mat_specs=[{"faces": 1}], bones=make_bones(PM, 1), name="三角形")),
        ("rich", rich_model(mods)),
        ("multi_material", make_model(mods, seed=7, n_vertices=60, mat_specs=[{"faces": 10 + i, "edge": bool(i % 2), "double_sided": bool(i % 3), "ground_shadow": bool(i % 2),
                                                                              "self_shadow_map": bool(i % 4), "self_shadow": bool(i % 5)} for i in range(12)])),
        ("bones_morphs", make_model(mods, seed=11, n_vertices=50, mat_specs=[{"faces": 8}, {"faces": 9}, {"faces": 7}], bones=make_bones(PM, 9),
                                    morphs=make_hide_morphs(PM, 6, 3))),
        ("v255", make_model(mods, seed=255, n_vertices=255, mat_specs=[{"faces": 255}])),
        ("v256", make_model(mods, seed=256, n_vertices=256, mat_specs=[{"faces": 256}])),
        ("v65535", make_model(mods, seed=65535, n_vertices=65535, mat_specs=[{"faces": 65535}])),
        ("v65536", make_model(mods, seed=65536, n_vertices=65536, mat_specs=[{"faces": 65536}])),
        ("bones128", make_model(mods, seed=128, n_vertices=6, mat_specs=[{"faces": 6}], bones=make_bones(PM, 128))),
        ("japanese", make_model(mods, seed=5, n_vertices=12, mat_specs=[{"faces": 12, "name": "石畳🪨の床"}], name="ステージ🎪", comment="1行目\r\n2行目 \U0001F600",
                                bones=[PM.Bone(name="全ての親"), PM.Bone(name="ＡＢＣＤＥＦＧ", parent=0)])),
    ]
    bad = []
    for name, model in models:
        mine = ctx.path("identical", name + "_mine.pmx")
        ref = ctx.path("identical", name + "_mmdtools.pmx")
        mods.writer.save(mine, model)
        ctx.oracle.save(ref, oracle_from_model(ctx.oracle, model), add_uv_count=0)
        a, b = read_bytes(mine), read_bytes(ref)
        if a != b:
            first = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
            bad.append("%s: MMD Tools の writer とバイト列が違う（自前 %d バイト / MMD Tools %d バイト、最初の差は %d バイト目）" % (name, len(a), len(b), first))
    need_empty(bad, "MMD Tools の writer との一致")


# ---------------------------------------------------------------------------
# (c) 外から来た PMX を自前 reader で読む
# ---------------------------------------------------------------------------

def build_oracle_rich(pmx, big=False, encoding=None):
    """MMD Tools 自身の書き出し機構で、全部入りの PMX モデルを作る（ボーンの全フラグ・全モーフ種類・剛体・ジョイント）。"""
    rng = np.random.default_rng(42)
    m = pmx.Model()
    m.name, m.name_e = "リッチモデル", "Rich"
    m.comment, m.comment_e = "コメント\r\n二行目", "comment"
    n_v = 300 if big else 12
    n_extra_bones = 200 if big else 0
    n_tex = 130 if big else 3
    n_mat = 130 if big else 4
    n_extra_morph = 130 if big else 0
    n_extra_rigids = 130 if big else 0
    for i in range(n_tex):
        t = pmx.Texture()
        t.path = os.path.join("tex", "日本語%d.png" % i) if i % 2 else os.path.join("tex", "t%d.png" % i)
        m.textures.append(t)

    def f3():
        return tuple(float(x) for x in rng.standard_normal(3))

    n_bones = 8 + n_extra_bones
    for i in range(n_v):
        v = pmx.Vertex()
        v.co, v.normal = f3(), f3()
        v.uv = (float(rng.random()), float(rng.random()))
        v.additional_uvs = [tuple(float(x) for x in rng.random(4)) for _ in range(2)]
        w = pmx.BoneWeight()
        kind = i % 4
        b = [int(x) for x in rng.integers(0, n_bones, 4)]
        if kind == 0:
            w.type, w.bones, w.weights = w.BDEF1, [b[0]], []
        elif kind == 1:
            w.type, w.bones, w.weights = w.BDEF2, b[:2], [0.25]
        elif kind == 2:
            w.type, w.bones, w.weights = w.BDEF4, b, [0.4, 0.3, 0.2, 0.1]
        else:
            w.type, w.bones = w.SDEF, b[:2]
            w.weights = pmx.BoneWeightSDEF(0.75, f3(), f3(), f3())
        v.weight = w
        v.edge_scale = 0.5 + (i % 3) * 0.25
        m.vertices.append(v)
    n_faces = n_v
    for i in range(n_faces):
        m.faces.append((i % n_v, (i + 1) % n_v, (i + 2) % n_v))
    per = [n_faces // n_mat] * n_mat
    per[-1] += n_faces - sum(per)
    for i in range(n_mat):
        mat = pmx.Material()
        mat.name, mat.name_e = "材質%d" % i, "mat%d" % i
        mat.diffuse = (0.5, 0.25, 0.75, 1.0 - 0.1 * (i % 5))
        mat.specular = (0.1, 0.2, 0.3)
        mat.shininess = 5.0 + i
        mat.ambient = (0.4, 0.5, 0.6)
        mat.is_double_sided = bool(i % 2)
        mat.enabled_drop_shadow = bool(i % 3)
        mat.enabled_self_shadow_map = bool(i % 4)
        mat.enabled_self_shadow = bool(i % 5)
        mat.enabled_toon_edge = bool(i % 2)
        mat.edge_color = (0.0, 0.1, 0.2, 1.0)
        mat.edge_size = 1.0 + i
        mat.texture = i % n_tex if i % 3 else -1
        mat.sphere_texture = (i + 1) % n_tex if i % 2 else -1
        mat.sphere_texture_mode = i % 4 if mat.sphere_texture >= 0 else 0
        mat.is_shared_toon_texture = bool(i % 2)
        mat.toon_texture = (i % 10) if mat.is_shared_toon_texture else (i % n_tex)
        mat.comment = "メモ%d" % i
        mat.vertex_count = per[i] * 3
        m.materials.append(mat)

    def bone(name, loc, parent, **kw):
        bn = pmx.Bone()
        bn.name, bn.name_e, bn.location, bn.parent = name, name + "_e", loc, parent
        for k, v in kw.items():
            setattr(bn, k, v)
        return bn

    link_a = pmx.IKLink()
    link_a.target, link_a.minimumAngle, link_a.maximumAngle = 6, (-3.1, 0.0, 0.0), (-0.01, 0.0, 0.0)
    link_b = pmx.IKLink()
    link_b.target = 1
    m.bones = [
        bone("全ての親", (0, 0, 0), -1, displayConnection=(0.0, 1.0, 0.0)),
        bone("センター", (0, 8, 0), 0, displayConnection=(0.0, 1.0, 0.0), transform_order=1),
        bone("上半身", (0, 12, 0), 1, displayConnection=3),
        bone("頭", (0, 16, 0), 2, displayConnection=(0.0, 1.0, 0.0), hasAdditionalRotate=True, additionalTransform=(2, 0.5)),
        bone("左足ＩＫ", (1, 1, 0), 0, displayConnection=(0.0, 0.0, 1.0), isIK=True, target=5, loopCount=40,
             rotationConstraint=0.5, ik_links=[link_a, link_b], transform_order=2),
        bone("左足首", (1, 2, 0), 4, displayConnection=(0.0, -1.0, 0.0), hasAdditionalLocation=True,
             additionalTransform=(1, 1.0), axis=(0.0, 1.0, 0.0)),
        bone("左ひざ", (1, 4, 0), 5, displayConnection=(0.0, 1.0, 0.0), localCoordinate=pmx.Coordinate((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
             transAfterPhis=True, transform_order=2, isRotatable=False),
        bone("外親", (3, 0, 0), 0, displayConnection=(0.0, 1.0, 0.0), externalTransKey=7, isControllable=False, visible=False),
    ] + [bone("E%d" % i, (float(i), 0.0, 0.0), 0, displayConnection=(0.0, 1.0, 0.0)) for i in range(n_extra_bones)]

    def vmorph(name, kind_cls, cat, offsets, **kw):
        mo = kind_cls(name, name + "_e", cat, **kw)
        mo.offsets = offsets
        return mo

    def off_vertex(i):
        o = pmx.VertexMorphOffset()
        o.index, o.offset = i, f3()
        return o

    def off_uv(i):
        o = pmx.UVMorphOffset()
        o.index, o.offset = i, tuple(float(x) for x in rng.random(4))
        return o

    def off_bone(i, rot):
        o = pmx.BoneMorphOffset()
        o.index, o.location_offset, o.rotation_offset = i, f3(), rot
        return o

    def off_group(mi, f):
        o = pmx.GroupMorphOffset()
        o.morph, o.factor = mi, f
        return o

    mm = pmx.MaterialMorphOffset()
    mm.index, mm.offset_type = 1, 1
    mm.diffuse_offset, mm.specular_offset, mm.shininess_offset = (0.1, 0.2, 0.3, 0.4), (0.1, 0.1, 0.1), 2.0
    mm.ambient_offset, mm.edge_color_offset, mm.edge_size_offset = (0.2, 0.2, 0.2), (0.3, 0.3, 0.3, 0.3), 0.5
    mm.texture_factor, mm.sphere_texture_factor, mm.toon_texture_factor = (0.1,) * 4, (0.2,) * 4, (0.3,) * 4
    m.morphs = [
        vmorph("目", pmx.VertexMorph, 2, [off_vertex(i) for i in range(min(5, n_v))]),
        vmorph("グループ", pmx.GroupMorph, 4, [off_group(0, 0.5), off_group(0, 1.0)]),
        vmorph("ボーン", pmx.BoneMorph, 4, [off_bone(1, (0.0, 0.0, 0.0, 1.0)), off_bone(2, (0.1, 0.2, 0.3, 0.9))]),
        vmorph("UV0", pmx.UVMorph, 4, [off_uv(0), off_uv(1)], type_index=3),
        vmorph("UV1", pmx.UVMorph, 4, [off_uv(2)], type_index=4),
        vmorph("UV2", pmx.UVMorph, 4, [off_uv(3), off_uv(4), off_uv(5)], type_index=5),
        vmorph("UV3", pmx.UVMorph, 4, [off_uv(6)], type_index=6),
        vmorph("UV4", pmx.UVMorph, 4, [off_uv(7)], type_index=7),
        vmorph("材質", pmx.MaterialMorph, 4, [mm]),
        vmorph("ボーン回転なし", pmx.BoneMorph, 4, [off_bone(1, (0.0, 0.0, 0.0, 0.0))]),   # 全部 0 の回転は MMD Tools が (0,0,0,1) として扱う
    ] + [vmorph("X%d" % i, pmx.VertexMorph, 1, [off_vertex(i % n_v)]) for i in range(n_extra_morph)]

    m.display[0].data = [(0, 0)]
    m.display[1].data = [(1, i) for i in range(len(m.morphs))]
    d1 = pmx.Display()
    d1.name, d1.name_e, d1.data = "ＩＫ", "IK", [(0, 4)]
    d2 = pmx.Display()
    d2.name, d2.name_e, d2.data = "体", "Body", [(0, 1), (0, 2), (0, 3)]
    m.display += [d1, d2]

    for i in range(4 + n_extra_rigids):
        r = pmx.Rigid()
        r.name, r.name_e = "剛体%d" % i, "rigid%d" % i
        r.bone = None if i == 3 else i % n_bones
        r.collision_group_number, r.collision_group_mask = i % 16, 0xFFFD
        r.type, r.size, r.location, r.rotation = i % 3, f3(), f3(), f3()
        r.mass, r.velocity_attenuation, r.rotation_attenuation, r.bounce, r.friction = 1.5, 0.9, 0.8, 0.1, 0.5
        r.mode = i % 3
        m.rigids.append(r)
    for i in range(3):
        j = pmx.Joint()
        j.name, j.name_e, j.mode = "ジョイント%d" % i, "joint%d" % i, 0
        j.src_rigid, j.dest_rigid = i, i + 1 + (n_extra_rigids if i == 2 else 0)
        j.location, j.rotation = f3(), f3()
        j.minimum_location, j.maximum_location = f3(), f3()
        j.minimum_rotation, j.maximum_rotation = f3(), f3()
        j.spring_constant, j.spring_rotation_constant = f3(), f3()
        m.joints.append(j)
    return m


def save_oracle(pmx, model, path, add_uv=2, charset=None):
    if charset is None:
        pmx.save(path, model, add_uv_count=add_uv)
        return
    with pmx.FileWriteStream(path) as fs:                    # UTF-8 など、通常の save() では作れない形
        header = pmx.Header(model)
        header.additional_uvs = add_uv
        header.encoding = pmx.Encoding(charset)
        header.save(fs)
        fs.setHeader(header)
        model.save(fs)


def compare_foreign(ctx, path, label, *, check_textures=False, expect_validate_clean=True):
    mods = ctx.mods
    t0 = time.perf_counter()
    pf = mods.reader.load(path)
    t_mine = time.perf_counter() - t0
    om = ctx.oracle.load(path)
    problems = ["自前reader vs MMD Tools: " + x for x in diff_vs_oracle(mods, pf, om, path)]
    if pf.warnings:
        problems += ["reader の警告: " + x for x in pf.warnings]
    if expect_validate_clean:
        problems += ["validate(generic): " + x for x in mods.reader.validate(path, stage2pmx=False, check_textures=check_textures)]
    need_empty(problems, "%s で自前 reader と MMD Tools の読み結果が違う" % label)
    return {"label": label, "summary": mods.reader.summarize(pf), "reader_sec": round(t_mine, 3)}


@case("foreign_oracle_written_rich_model")
def t_foreign_rich(ctx):
    pmx = ctx.oracle
    out = {}
    for big in (False, True):
        model = build_oracle_rich(pmx, big=big)
        path = ctx.path("foreign", "rich_%s.pmx" % ("big" if big else "small"))
        save_oracle(pmx, model, path)
        info = compare_foreign(ctx, path, "MMD Tools が書いた rich モデル(%s)" % ("インデックス大" if big else "小"))
        pf = ctx.mods.reader.load(path)
        sizes = (pf.header.vertex_index_size, pf.header.texture_index_size, pf.header.material_index_size,
                 pf.header.bone_index_size, pf.header.morph_index_size, pf.header.rigid_index_size)
        if big:
            need(sizes == (2, 2, 2, 2, 2, 2), "big の想定のインデックスサイズでない: %r" % (sizes,))
        else:
            need(sizes == (1, 1, 1, 1, 1, 1), "small の想定のインデックスサイズでない: %r" % (sizes,))
        out["big" if big else "small"] = info["summary"]
    return out


@case("foreign_utf8_encoding")
def t_foreign_utf8(ctx):
    pmx = ctx.oracle
    model = build_oracle_rich(pmx, big=False)
    path = ctx.path("foreign", "rich_utf8.pmx")
    save_oracle(pmx, model, path, charset="utf-8")
    pf = ctx.mods.reader.load(path)
    need(pf.header.encoding == 1, "UTF-8 の指定を読み取れていない")
    compare_foreign(ctx, path, "UTF-8 の PMX")
    problems = ctx.mods.reader.validate(path, stage2pmx=True, check_textures=False)
    need(any("UTF-16LE" in x for x in problems), "stage2pmx プロファイルで UTF-8 が指摘されない: %s" % problems)


@case("foreign_real_world_samples")
def t_foreign_real(ctx):
    found = [os.path.join(SAMPLE_DIR, n) for n in ("初音ミク.pmx", "巡音ルカ.pmx") if os.path.isfile(os.path.join(SAMPLE_DIR, n))]
    if not found:
        raise Skip("MMD Tools のサンプル PMX が無い（%s）" % SAMPLE_DIR)
    out = []
    for path in found:
        out.append(compare_foreign(ctx, path, os.path.basename(path), check_textures=True))
    return {"files": out}


@case("foreign_mmd_tools_exporter_roundtrip")
def t_foreign_exporter(ctx):
    """MMD Tools の importer で実モデルを読み込み、exporter で書き出した PMX を読む（exporter 製の PMX の確認）。"""
    register_mmd_tools(ctx)
    src = os.path.join(SAMPLE_DIR, "初音ミク.pmx")
    if not os.path.isfile(src):
        raise Skip("サンプル PMX が無い")
    import bpy
    res = bpy.ops.mmd_tools.import_model(filepath=src, scale=0.08)
    need("FINISHED" in res, "MMD Tools のインポートが失敗: %r" % (res,))
    roots = [o for o in bpy.data.objects if getattr(o, "mmd_type", "") == "ROOT"]
    need(len(roots) == 1, "ルートが %d 個" % len(roots))
    for o in bpy.data.objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = roots[0]
    roots[0].select_set(True)
    out = ctx.path("foreign", "miku_reexport.pmx")
    res = bpy.ops.mmd_tools.export_pmx(filepath=out, scale=0.08, log_level="ERROR")
    need("FINISHED" in res and os.path.isfile(out), "MMD Tools のエクスポートが失敗: %r" % (res,))
    info = compare_foreign(ctx, out, "MMD Tools exporter が書いた PMX", check_textures=False)
    return info


@case("foreign_v01_test_stage")
def t_foreign_v01(ctx):
    if not os.path.isfile(V01_STAGE_PMX):
        raise Skip("v0.1 の変換結果が無い: %s" % V01_STAGE_PMX)
    return compare_foreign(ctx, V01_STAGE_PMX, "v0.1 が書いた test_stage.pmx", check_textures=True)


# ---------------------------------------------------------------------------
# reader / validate の異常検出と PMX 2.1
# ---------------------------------------------------------------------------

class Raw:
    """バイト列を直接組み立てる小さな道具（PMX 2.1 や壊れたファイルを作るため。reader の実装とは独立に書いた）。"""

    def __init__(self, version=2.0, encoding=0, add_uv=0, sizes=(1, 1, 1, 1, 1, 1)):
        self.version, self.encoding, self.add_uv, self.sizes = version, encoding, add_uv, sizes
        self.charset = "utf-16-le" if encoding == 0 else "utf-8"

    def header(self):
        return b"PMX " + struct.pack("<f", self.version) + bytes([8, self.encoding, self.add_uv, *self.sizes])

    def text(self, s):
        b = s.encode(self.charset)
        return struct.pack("<i", len(b)) + b

    def sidx(self, which, v):      # 符号付き: which = 1(テクスチャ) 2(材質) 3(ボーン) 4(モーフ) 5(剛体)
        return struct.pack({1: "<b", 2: "<h", 4: "<i"}[self.sizes[which]], v)

    def uidx(self, v):              # 頂点（符号なし）
        return struct.pack({1: "<B", 2: "<H", 4: "<I"}[self.sizes[0]], v)

    def vertex(self, pos=(0, 0, 0), nrm=(0, 1, 0), uv=(0, 0), wtype=0, bones=(0,), weights=(), sdef=None, edge=1.0):
        b = struct.pack("<3f3f2f", *pos, *nrm, *uv) + b"".join(struct.pack("<4f", 0, 0, 0, 0) for _ in range(self.add_uv))
        b += bytes([wtype])
        if wtype == 0:
            b += self.sidx(3, bones[0])
        elif wtype == 1:
            b += self.sidx(3, bones[0]) + self.sidx(3, bones[1]) + struct.pack("<f", weights[0])
        elif wtype in (2, 4):
            b += b"".join(self.sidx(3, x) for x in bones) + struct.pack("<4f", *weights)
        else:
            b += self.sidx(3, bones[0]) + self.sidx(3, bones[1]) + struct.pack("<f", weights[0])
            b += struct.pack("<9f", *sdef)
        return b + struct.pack("<f", edge)

    def material(self, name="m", tex=-1, sphere=-1, sphere_mode=0, toon_shared=1, toon=0, flags=0x01, index_count=3):
        b = self.text(name) + self.text("") + struct.pack("<4f3ff3fB4ff", 1, 1, 1, 1, 0, 0, 0, 5, 0.5, 0.5, 0.5, flags, 0, 0, 0, 1, 1.0)
        b += self.sidx(1, tex) + self.sidx(1, sphere) + struct.pack("<b", sphere_mode)
        if toon_shared:
            b += struct.pack("<bb", 1, toon)
        else:
            b += struct.pack("<b", 0) + self.sidx(1, toon)
        return b + self.text("") + struct.pack("<i", index_count)

    def bone(self, name="b", pos=(0, 0, 0), parent=-1, layer=0, flags=0x001E, tail=(0, 1, 0), extra=b""):
        b = self.text(name) + self.text("") + struct.pack("<3f", *pos) + self.sidx(3, parent) + struct.pack("<iH", layer, flags)
        b += (self.sidx(3, tail) if flags & 1 else struct.pack("<3f", *tail))
        return b + extra

    def frame(self, name, special, items):
        b = self.text(name) + self.text("") + bytes([special]) + struct.pack("<i", len(items))
        for kind, idx in items:
            b += bytes([kind]) + self.sidx(3 if kind == 0 else 4, idx)
        return b

    def morph_header(self, name, kind, count, panel=4):
        return self.text(name) + self.text("") + struct.pack("<bbi", panel, kind, count)

    def file(self, *, vertices=(), faces=(), textures=(), materials=(), bones=(), morphs=(), frames=(),
             rigids=(), joints=(), softbodies=None, tail=b""):
        out = [self.header(), self.text("raw"), self.text("raw_e"), self.text(""), self.text("")]
        out += [struct.pack("<i", len(vertices))] + list(vertices)
        out += [struct.pack("<i", len(faces) * 3)] + [self.uidx(i) for f in faces for i in f]
        out += [struct.pack("<i", len(textures))] + [self.text(t) for t in textures]
        out += [struct.pack("<i", len(materials))] + list(materials)
        out += [struct.pack("<i", len(bones))] + list(bones)
        out += [struct.pack("<i", len(morphs))] + list(morphs)
        out += [struct.pack("<i", len(frames))] + list(frames)
        out += [struct.pack("<i", len(rigids))] + list(rigids)
        out += [struct.pack("<i", len(joints))] + list(joints)
        if softbodies is not None:
            out += [struct.pack("<i", len(softbodies))] + list(softbodies)
        out.append(tail)
        return b"".join(out)


def raw_valid(raw, **over):
    """最小の正しい PMX（三角形 1 枚・ボーン 1・表示枠 2）。引数で一部を差し替える。"""
    parts = dict(
        vertices=[raw.vertex((0, 0, 0)), raw.vertex((1, 0, 0)), raw.vertex((0, 0, 1))],
        faces=[(0, 1, 2)], textures=[], materials=[raw.material(index_count=3)],
        bones=[raw.bone("全ての親")], morphs=[],
        frames=[raw.frame("Root", 1, [(0, 0)]), raw.frame("表情", 1, [])])
    parts.update(over)
    return raw.file(**parts)


def validate_bytes(ctx, data, name, **kw):
    path = ctx.path("raw", name + ".pmx")
    with open(path, "wb") as fh:
        fh.write(data)
    return ctx.mods.reader.validate(path, **kw)


@case("reader_validate_clean_minimal_file")
def t_raw_clean(ctx):
    raw = Raw()
    data = raw_valid(raw)
    need_empty(validate_bytes(ctx, data, "clean", check_textures=False), "正しいファイルに問題が出た")
    need_empty(validate_bytes(ctx, data, "clean_generic", stage2pmx=False, check_textures=False), "正しいファイルに問題が出た(generic)")


@case("validate_detects_corruption")
def t_corrupt(ctx):
    raw = Raw()
    good = raw_valid(raw)
    checks = []

    def must(name, data, keyword, **kw):
        kw.setdefault("check_textures", False)
        problems = validate_bytes(ctx, data, name, **kw)
        if not any(keyword in p for p in problems):
            checks.append("%s: 「%s」を指摘しない（%s）" % (name, keyword, problems[:3]))

    must("trailing_garbage", good + b"\x01\x02\x03", "余り")
    must("bad_signature", b"XXX " + good[4:], "PMX ファイルではありません")
    must("bad_version", good[:4] + struct.pack("<f", 3.0) + good[8:], "バージョン")
    must("bad_encoding", good[:9] + bytes([5]) + good[10:], "文字コード")
    must("bad_index_size", good[:11] + bytes([3]) + good[12:], "インデックスサイズ")
    must("face_out_of_range", raw_valid(raw, faces=[(0, 1, 3)]), "範囲外")
    must("face_count_mismatch", raw_valid(raw, materials=[raw.material(index_count=6)]), "一致しません")
    must("material_index_count_not_multiple_of_3", raw_valid(raw, materials=[raw.material(index_count=4)]), "3 の倍数")
    must("material_texture_out_of_range", raw_valid(raw, materials=[raw.material(tex=2)]), "範囲外")
    must("material_toon_shared_range", raw_valid(raw, materials=[raw.material(toon=12)]), "共有トゥーン")
    must("material_sphere_mode", raw_valid(raw, materials=[raw.material(sphere_mode=7)]), "スフィアモード")
    must("material_v20_flag_bits", raw_valid(raw, materials=[raw.material(flags=0x41)]), "未定義の描画フラグ")
    must("bone_parent_out_of_range", raw_valid(raw, bones=[raw.bone("a", parent=5)]), "範囲外")
    must("bone_parent_cycle", raw_valid(raw, bones=[raw.bone("a", parent=1), raw.bone("b", parent=0)],
                                        frames=[raw.frame("Root", 1, [(0, 0), (0, 1)]), raw.frame("表情", 1, [])]), "輪")
    must("bone_reserved_flag", raw_valid(raw, bones=[raw.bone("a", flags=0x001E | 0x0040)]), "未定義のフラグ")
    must("bone_tail_bone_out_of_range", raw_valid(raw, bones=[raw.bone("a", flags=0x001F, tail=4)]), "接続先")
    must("vertex_bone_out_of_range", raw_valid(raw, vertices=[raw.vertex(bones=(2,)), raw.vertex(), raw.vertex()]), "ボーン番号")
    must("vertex_nan", raw_valid(raw, vertices=[raw.vertex(pos=(float("nan"), 0, 0)), raw.vertex(), raw.vertex()]), "NaN")
    must("vertex_weights_sum", raw_valid(raw, vertices=[raw.vertex(wtype=1, bones=(0, 0), weights=(1.5,)), raw.vertex(), raw.vertex()]), "重み")
    must("vertex_qdef_in_v20", raw_valid(raw, vertices=[raw.vertex(wtype=4, bones=(0, 0, 0, 0), weights=(1, 0, 0, 0)), raw.vertex(), raw.vertex()]), "QDEF")
    must("morph_vertex_out_of_range",
         raw_valid(raw, morphs=[raw.morph_header("m", 1, 1) + raw.uidx(9) + struct.pack("<3f", 0, 0, 0)],
                   frames=[raw.frame("Root", 1, [(0, 0)]), raw.frame("表情", 1, [(1, 0)])]), "頂点番号")
    must("morph_unknown_type", raw_valid(raw, morphs=[raw.morph_header("m", 99, 0)]), "種別")
    must("morph_material_out_of_range",
         raw_valid(raw, morphs=[raw.morph_header("m", 8, 1) + raw.sidx(2, 5) + struct.pack("<b4f3ff3f4ff4f4f4f", 0, *([1.0] * 28))],
                   frames=[raw.frame("Root", 1, [(0, 0)]), raw.frame("表情", 1, [(1, 0)])]), "材質番号")
    bad_frame = raw.text("Root") + raw.text("") + bytes([1]) + struct.pack("<i", 1) + bytes([2, 0])   # 項目種別 2 は存在しない
    must("frame_bad_item_kind", raw_valid(raw, frames=[bad_frame, raw.frame("表情", 1, [])]), "項目種別")
    must("frame_bone_out_of_range", raw_valid(raw, frames=[raw.frame("Root", 1, [(0, 0), (0, 7)]), raw.frame("表情", 1, [])]), "範囲外")
    must("frame_special_flag", raw_valid(raw, frames=[raw.frame("Root", 2, [(0, 0)]), raw.frame("表情", 1, [])]), "special")
    must("rigid_out_of_range_bone",
         raw_valid(raw, rigids=[raw.text("r") + raw.text("") + raw.sidx(3, 9) + struct.pack("<bHb", 0, 65535, 0)
                                + struct.pack("<9f", *([1.0] * 9)) + struct.pack("<5f", *([1.0] * 5)) + struct.pack("<b", 0)]), "ボーン番号")
    must("joint_rigid_out_of_range",
         raw_valid(raw, joints=[raw.text("j") + raw.text("") + struct.pack("<b", 0) + raw.sidx(5, 3) + raw.sidx(5, 4) + struct.pack("<24f", *([0.0] * 24))]), "剛体")
    need_empty(checks, "壊れたファイルの検出漏れ")

    # stage2pmx 向けの約束違反
    must("s2p_two_roots_unregistered_bone",
         raw_valid(raw, bones=[raw.bone("全ての親"), raw.bone("未登録", parent=0)]), "表示枠にも登録されていません")
    must("s2p_dup_bone_names",
         raw_valid(raw, bones=[raw.bone("全ての親"), raw.bone("全ての親", parent=0)],
                   frames=[raw.frame("Root", 1, [(0, 0), (0, 1)]), raw.frame("表情", 1, [])]), "重複")
    must("s2p_long_bone_name", raw_valid(raw, bones=[raw.bone("あいうえおかきくけ")]), "バイト")
    must("s2p_no_root_frame", raw_valid(raw, frames=[raw.frame("枠", 0, [(0, 0)]), raw.frame("表情", 1, [])]), "Root")
    must("s2p_texture_slash", raw_valid(raw, textures=["tex/a.png"], materials=[raw.material(tex=0)]), "'/'")
    must("s2p_texture_absolute", raw_valid(raw, textures=["C:\\a.png"], materials=[raw.material(tex=0)]), "絶対パス")
    must("s2p_texture_missing_file", raw_valid(raw, textures=["tex\\nothing.png"], materials=[raw.material(tex=0)]),
         "見つかりません", check_textures=True)
    must("s2p_bdef2", raw_valid(raw, vertices=[raw.vertex(wtype=1, bones=(0, 0), weights=(0.5,)), raw.vertex(), raw.vertex()]), "BDEF1 以外")
    must("s2p_add_uv", raw_valid(Raw(add_uv=1)), "追加UV")
    need_empty(checks, "このツールの約束違反の検出漏れ")


@case("reader_never_hangs_or_crashes_on_truncated_files")
def t_truncated(ctx):
    """いろいろな位置で切ったファイルを読んでも、PmxFormatError か問題リストになる（クラッシュ・暴走しない）。"""
    mods = ctx.mods
    model = rich_model(mods)
    path = ctx.path("raw", "rich_for_truncation.pmx")
    mods.writer.save(path, model)
    data = read_bytes(path)
    data21 = v21_bytes()
    cuts = sorted(set(list(range(0, 200, 7)) + list(range(200, len(data), max(1, len(data) // 150))) + [len(data) - 1, len(data) - 8]))
    jobs = [(data, c) for c in cuts] + [(data21, c) for c in range(0, len(data21))]
    start = time.perf_counter()
    bad = []
    for full, cut in jobs:
        part = ctx.path("raw", "cut.pmx")
        with open(part, "wb") as fh:
            fh.write(full[:cut])
        try:
            problems = mods.reader.validate(part, stage2pmx=True, check_textures=False)
        except Exception as exc:
            bad.append("切り位置 %d: 想定外の例外 %s: %s" % (cut, type(exc).__name__, exc))
            continue
        if not problems:
            bad.append("切り位置 %d: 問題が出なかった" % cut)
        try:
            mods.reader.load(part)
        except mods.reader.PmxFormatError:
            pass
        except Exception as exc:
            bad.append("切り位置 %d: load が想定外の例外 %s" % (cut, type(exc).__name__))
    need_empty(bad, "途中で切れたファイルの扱い")
    need(time.perf_counter() - start < 30, "切れたファイルの検査に時間がかかりすぎ")
    return {"cuts": len(jobs)}


@case("reader_accepts_extended_global_settings")
def t_global_ext(ctx):
    """グローバル設定が 8 バイトより長い（将来の拡張）ファイルでも、余りのバイトを読み飛ばして最後まで読める（validate は仕様外として指摘する）。"""
    raw = Raw()
    good = raw_valid(raw)
    ext = good[:8] + bytes([10]) + good[9:17] + bytes([7, 7]) + good[17:]
    path = ctx.path("raw", "global_ext.pmx")
    with open(path, "wb") as fh:
        fh.write(ext)
    pf = ctx.mods.reader.load(path)
    need(pf.header.global_count == 10 and pf.name == "raw" and len(pf.positions) == 3, "拡張されたグローバル設定が読めない")
    problems = ctx.mods.reader.validate(path, check_textures=False)       # 読めるが、仕様どおり(8)ではないので指摘はする
    need(len(problems) == 1 and "グローバル設定" in problems[0], "指摘が想定と違う: %s" % problems)


@case("reader_reads_random_garbage_safely")
def t_garbage(ctx):
    """ランダムにバイトを壊したファイルを読んでも、想定外の例外（IndexError など）を出さない。"""
    mods = ctx.mods
    path = ctx.path("raw", "rich_for_garbage.pmx")
    mods.writer.save(path, rich_model(mods))
    data = bytearray(read_bytes(path))
    rng = np.random.default_rng(123)
    bad = []
    for trial in range(120):
        mutated = bytearray(data)
        for _ in range(int(rng.integers(1, 6))):
            mutated[int(rng.integers(0, len(mutated)))] = int(rng.integers(0, 256))
        part = ctx.path("raw", "garbage.pmx")
        with open(part, "wb") as fh:
            fh.write(mutated)
        try:
            mods.reader.validate(part, stage2pmx=True, check_textures=False)
        except Exception as exc:
            bad.append("試行 %d: %s: %s" % (trial, type(exc).__name__, str(exc)[:100]))
    need_empty(bad, "壊れたバイトの扱い")


def soft_body_bytes(raw):
    sb = raw.text("ソフト") + raw.text("soft") + struct.pack("<b", 1) + raw.sidx(2, 0) + struct.pack("<bHB", 3, 0xFFFF, 5)
    sb += struct.pack("<iiffi", 4, 2, 1.5, 0.25, 3)
    sb += struct.pack("<12f", *[0.1 * i for i in range(12)]) + struct.pack("<6f", *[0.2 * i for i in range(6)])
    sb += struct.pack("<4i", 1, 2, 3, 4) + struct.pack("<3f", 0.5, 0.6, 0.7)
    sb += struct.pack("<i", 2) + raw.sidx(5, 0) + raw.uidx(1) + b"\x01" + raw.sidx(5, 0) + raw.uidx(2) + b"\x00"
    sb += struct.pack("<i", 2) + raw.uidx(0) + raw.uidx(2)
    return sb


def v21_bytes():
    raw = Raw(version=2.1)
    rigid = (raw.text("剛") + raw.text("") + raw.sidx(3, 0) + struct.pack("<bHb", 1, 0xFFFF, 1)
             + struct.pack("<9f", *range(9)) + struct.pack("<5f", 1, 2, 3, 4, 5) + struct.pack("<b", 1))
    joint = raw.text("J") + raw.text("") + struct.pack("<b", 5) + raw.sidx(5, 0) + raw.sidx(5, 0) + struct.pack("<24f", *range(24))
    morphs = [
        raw.morph_header("フリップ", 9, 2) + raw.sidx(4, 1) + struct.pack("<f", 0.5) + raw.sidx(4, 1) + struct.pack("<f", 1.0),
        raw.morph_header("インパルス", 10, 1) + raw.sidx(5, 0) + b"\x01" + struct.pack("<6f", 1, 2, 3, 4, 5, 6),
    ]
    data = raw_valid(raw,
                     vertices=[raw.vertex(wtype=4, bones=(0, 0, 0, 0), weights=(0.25, 0.25, 0.25, 0.25)),
                               raw.vertex(wtype=3, bones=(0, 0), weights=(0.5,), sdef=tuple(range(9))),
                               raw.vertex()],
                     materials=[raw.material(flags=0x01 | 0x20 | 0x40 | 0x80, index_count=3)],
                     morphs=morphs, frames=[raw.frame("Root", 1, [(0, 0)]), raw.frame("表情", 1, [(1, 0), (1, 1)])],
                     rigids=[rigid], joints=[joint], softbodies=[soft_body_bytes(raw)])
    return data


@case("reader_pmx_2_1_features")
def t_v21(ctx):
    """PMX 2.1: QDEF 頂点・フリップ/インパルスモーフ・ジョイント種別・ソフトボディ・材質の追加フラグ。

    注意: 2.1 の実ファイルは手元に無く、組み立ては仕様書の記憶に基づく（reader と同じ前提）。
    """
    data = v21_bytes()
    path = ctx.path("raw", "v21.pmx")
    with open(path, "wb") as fh:
        fh.write(data)
    pf = ctx.mods.reader.load(path)
    need(abs(pf.header.version - 2.1) < 1e-6, "バージョンが 2.1 でない")
    need(list(pf.weight_types) == [4, 3, 0], "重み種別 %r" % list(pf.weight_types))
    need(same_f(pf.weights[0], [0.25] * 4), "QDEF の重みが違う")
    need(same_f(pf.sdef_c[1], [0, 1, 2]) and same_f(pf.sdef_r0[1], [3, 4, 5]) and same_f(pf.sdef_r1[1], [6, 7, 8]), "SDEF の値が違う")
    need(pf.materials[0].flags == 0xE1, "材質の描画フラグが違う")
    need([m.kind for m in pf.morphs] == [9, 10], "モーフ種別 %r" % [m.kind for m in pf.morphs])
    need(list(pf.morphs[0].data["index"]) == [1, 1] and same_f(pf.morphs[0].data["rate"], [0.5, 1.0]), "フリップモーフの中身が違う")
    need(same_f(pf.morphs[1].data["velocity"], [[1, 2, 3]]) and same_f(pf.morphs[1].data["torque"], [[4, 5, 6]]), "インパルスモーフの中身が違う")
    need(pf.joints[0].kind == 5 and same_f(pf.joints[0].spring_rotate, [21, 22, 23]), "ジョイントの値が違う")
    need(len(pf.soft_bodies) == 1, "ソフトボディが読めていない")
    sb = pf.soft_bodies[0]
    need((sb.shape, sb.group, sb.no_collision_mask, sb.flags, sb.blink_distance, sb.cluster_count, sb.aero_model)
         == (1, 3, 0xFFFF, 5, 4, 2, 3), "ソフトボディの設定が違う")
    need(sb.iteration == (1, 2, 3, 4) and sb.anchors == [(0, 1, 1), (0, 2, 0)] and sb.pin_vertices == [0, 2],
         "ソフトボディのアンカー・固定頂点が違う: %r %r" % (sb.anchors, sb.pin_vertices))
    need(same_f(sb.config, [0.1 * i for i in range(12)]), "ソフトボディの config が違う")
    need(pf.trailing_bytes == 0 and not pf.warnings, "余りか警告がある: %s %d" % (pf.warnings, pf.trailing_bytes))
    problems = ctx.mods.reader.validate(path, stage2pmx=False, check_textures=False)
    need_empty(problems, "2.1 の正しいファイルに問題が出た")
    # 2.0 のヘッダで 2.1 専用の中身（QDEF・モーフ種別 9）があれば指摘される
    old = bytearray(data)
    old[4:8] = struct.pack("<f", 2.0)
    path20 = ctx.path("raw", "v21_as_20.pmx")
    with open(path20, "wb") as fh:
        fh.write(old)
    got = ctx.mods.reader.validate(path20, stage2pmx=False, check_textures=False)
    need(got, "2.0 の名前で 2.1 専用の中身があるのに指摘されない")


@case("reader_variable_weight_mix_is_walked_correctly")
def t_mixed_weights(ctx):
    """頂点の重み種別が混在しても、全頂点が正しい位置から読める（高速経路でない側）。"""
    raw = Raw(add_uv=2, sizes=(2, 1, 1, 2, 1, 1))
    verts = []
    expect = []
    rng = np.random.default_rng(9)
    for i in range(500):
        t = int(rng.integers(0, 4))
        pos = tuple(float(x) for x in rng.standard_normal(3))
        b = [int(x) for x in rng.integers(0, 300, 4)]
        if t == 0:
            verts.append(raw.vertex(pos=pos, wtype=0, bones=(b[0],)))
        elif t == 1:
            verts.append(raw.vertex(pos=pos, wtype=1, bones=b[:2], weights=(0.125,)))
        elif t == 2:
            verts.append(raw.vertex(pos=pos, wtype=2, bones=b, weights=(0.5, 0.25, 0.125, 0.125)))
        else:
            verts.append(raw.vertex(pos=pos, wtype=3, bones=b[:2], weights=(0.25,), sdef=tuple(float(x) for x in rng.random(9))))
        expect.append((t, pos, b))
    bones = [raw.bone("B%d" % i, parent=-1 if i == 0 else 0) for i in range(300)]
    frames = [raw.frame("Root", 1, [(0, 0)]), raw.frame("表情", 1, []), raw.frame("全部", 0, [(0, i) for i in range(1, 300)])]
    data = raw.file(vertices=verts, faces=[(i, (i + 1) % 500, (i + 2) % 500) for i in range(500)], textures=[],
                    materials=[raw.material(index_count=1500)], bones=bones, morphs=[], frames=frames)
    path = ctx.path("raw", "mixed_weights.pmx")
    with open(path, "wb") as fh:
        fh.write(data)
    pf = ctx.mods.reader.load(path)
    need(len(pf.positions) == 500, "頂点数 %d" % len(pf.positions))
    for i, (t, pos, b) in enumerate(expect):
        if pf.weight_types[i] != t or not same_f(pf.positions[i], pos) or pf.weight_bones[i, 0] != b[0]:
            raise AssertionError("頂点 %d が合わない（種別 %d vs %d）" % (i, pf.weight_types[i], t))
    need(pf.trailing_bytes == 0 and not pf.warnings, "余りか警告: %s" % pf.warnings)
    om = ctx.oracle.load(path)
    need_empty(diff_vs_oracle(ctx.mods, pf, om, path), "混在重みで MMD Tools と違う")


# ---------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------

def run(ctx, only=None, no_big=False):
    results = []
    for name, fn in CASES:
        if only and only not in name:
            continue
        if no_big and name.startswith("perf_"):
            results.append({"name": name, "status": "skip", "seconds": 0.0, "detail": "--no-big"})
            continue
        t0 = time.perf_counter()
        entry = {"name": name}
        try:
            info = fn(ctx)
            entry["status"] = "pass"
            if info:
                entry["info"] = info
        except Skip as exc:
            entry["status"] = "skip"
            entry["detail"] = str(exc)
        except AssertionError as exc:
            entry["status"] = "fail"
            entry["detail"] = str(exc)
        except Exception as exc:
            entry["status"] = "fail"
            entry["detail"] = "%s: %s\n%s" % (type(exc).__name__, exc, traceback.format_exc(limit=6))
        entry["seconds"] = round(time.perf_counter() - t0, 3)
        results.append(entry)
        mark = {"pass": "PASS", "fail": "FAIL", "skip": "SKIP"}[entry["status"]]
        print("[%s] %s (%.2fs)%s" % (mark, name, entry["seconds"], "" if entry["status"] == "pass" else "\n    " + entry.get("detail", "").replace("\n", "\n    ")))
        sys.stdout.flush()
    return results


def main(argv):
    ap = argparse.ArgumentParser(description="PMX 入出力のテスト")
    ap.add_argument("--out", default=None, help="結果 JSON の出力先")
    ap.add_argument("--work", default=DEFAULT_WORK, help="作業フォルダ（生成した PMX を置く）")
    ap.add_argument("--only", default=None, help="名前にこの文字列を含むケースだけ実行")
    ap.add_argument("--no-big", action="store_true", help="100万頂点の性能テストと、3万個超のインデックス境界テストを飛ばす（速い確認用）")
    ap.add_argument("--mmd-tools", default=DEFAULT_MMD_TOOLS, help="答え合わせ用の MMD Tools のあるフォルダ")
    args = ap.parse_args(argv)

    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    ctx = Ctx(work, args.mmd_tools)
    ctx.quick = args.no_big
    ctx.mods = load_addon_modules()
    ctx.oracle, ctx.oracle_how = load_oracle(ctx)
    print("MMD Tools（答え合わせ用）: %s / bpy=%s / numpy %s / python %s" % (ctx.oracle_how, HAVE_BPY, np.__version__, sys.version.split()[0]))

    results = run(ctx, args.only, args.no_big)
    passed = sum(1 for r in results if r["status"] == "pass")
    failed = sum(1 for r in results if r["status"] == "fail")
    skipped = sum(1 for r in results if r["status"] == "skip")
    summary = {
        "test": "pmx_io", "ok": failed == 0, "passed": passed, "failed": failed, "skipped": skipped,
        "cases": results, "perf": ctx.perf,
        "env": {"oracle": ctx.oracle_how, "bpy": HAVE_BPY, "numpy": np.__version__, "python": sys.version.split()[0]},
    }
    out = args.out or os.path.join(work, "test_pmx_io_result.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("== PMX入出力テスト: %d 件成功 / %d 件失敗 / %d 件スキップ → %s" % (passed, failed, skipped, out))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    code = main(argv)
    sys.stdout.flush()
    sys.exit(code)
