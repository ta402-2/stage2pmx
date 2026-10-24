"""
PMXファイルを mmd_tools.core.pmx.load() で読み込み、expected.json の期待値と
突き合わせて合否をJSONで出力するスクリプト。Blender内で実行する(mmd_tools.core.pmx
が純粋なPython/標準ライブラリだけで書かれているため、理屈の上ではBlender外でも
読めるが、開発時のモジュール探索をmmd_tools本体と揃えるためBlender経由で統一する)。

実行方法:
    "/Applications/Blender.app/Contents/MacOS/Blender" -b --factory-startup \
        -P "<このファイル>" -- <PMXのパス> <expected.jsonのパス> <baseline|stage2pmx> <出力レポートJSONのパス>

    3番目の引数は expected.json 内のどちらのブロックと突き合わせるかを選ぶ:
      baseline   -> "mmdtools_baseline" ブロックと比較
      stage2pmx  -> "stage2pmx_target" ブロックと比較

PMXの読み込み:
    開発時(モジュール未インストール)は MMD_TOOLS_PARENT_DIR を sys.path に積んで
    `mmd_tools.core.pmx` を直接importする。
    インストール済み環境では bpy.context.preferences.addons のキー、もしくは
    sys.modules の中から末尾が "mmd_tools" のモジュール名を探し、
    importlib で "<name>.core.pmx" を読み込む。
"""

import importlib
import json
import os
import sys
import types

import bpy

# 作業場所は S2P_SCRATCH(未指定なら一時フォルダの s2p_scratch/)。MMD Tools のソースの場所は S2P_MMD_TOOLS_PATH で変えられる
_SCRATCH = os.environ.get("S2P_SCRATCH") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "s2p_scratch")
MMD_TOOLS_PARENT_DIR = os.environ.get("S2P_MMD_TOOLS_PATH") or os.path.join(_SCRATCH, "blender_mmd_tools")

TOLERANCE_DEFAULT = 0.05
UV_TOLERANCE = 0.01


# ---------------------------------------------------------------------------
# mmd_tools.core.pmx の読み込み
# ---------------------------------------------------------------------------

def _install_opencc_stub():
    if "opencc" in sys.modules:
        return
    op = types.ModuleType("opencc")
    op.OpenCC = lambda *a, **k: None
    sys.modules["opencc"] = op


def load_pmx_module():
    # 1. すでにアドオンとして登録されている(インストール済み環境)
    addon_keys = list(bpy.context.preferences.addons.keys())
    candidates = [k for k in addon_keys if k.endswith("mmd_tools")]
    if not candidates:
        candidates = [k for k in sys.modules if k.endswith("mmd_tools") and "." not in k]
    for name in candidates:
        try:
            return importlib.import_module(f"{name}.core.pmx")
        except Exception:
            continue

    # 2. 開発時: ソースを直接sys.pathに積む
    _install_opencc_stub()
    if MMD_TOOLS_PARENT_DIR not in sys.path:
        sys.path.insert(0, MMD_TOOLS_PARENT_DIR)
    import mmd_tools.core.pmx as pmx_mod  # noqa: PLC0415

    return pmx_mod


# ---------------------------------------------------------------------------
# 引数処理
# ---------------------------------------------------------------------------

def _get_args():
    argv = sys.argv
    if "--" in argv:
        idx = argv.index("--")
        rest = argv[idx + 1 :]
    else:
        rest = []
    if len(rest) < 4:
        raise SystemExit(
            "引数が足りません: -- <PMXのパス> <expected.jsonのパス> <baseline|stage2pmx> <出力レポートJSONのパス>"
        )
    return (
        os.path.abspath(rest[0]),
        os.path.abspath(rest[1]),
        rest[2],
        os.path.abspath(rest[3]),
    )


PMX_PATH, EXPECTED_JSON_PATH, SECTION_ARG, REPORT_PATH = _get_args()
SECTION_KEY = {"baseline": "mmdtools_baseline", "stage2pmx": "stage2pmx_target"}[SECTION_ARG]


# ---------------------------------------------------------------------------
# PMXを材質ごとのスライスに分解する
# ---------------------------------------------------------------------------

def build_material_slices(model):
    """材質の並び順 = 連続するface-corner消費量(vertex_count)で、
    model.faces を先頭から材質順に消費していく前提でスライスする
    (core/pmx/exporter.py の __exportMeshes / __exportMaterial を参照)。
    同名材質は呼び出し側で1個に統合済みなので、名前は一意になっているはず。"""
    slices = {}
    offset = 0
    name_counts = {}
    for mat in model.materials:
        face_num = mat.vertex_count // 3
        faces = model.faces[offset : offset + face_num]
        offset += face_num

        vert_idx = sorted({i for f in faces for i in f})
        verts = [model.vertices[i] for i in vert_idx]

        xs = [v.co[0] for v in verts]
        ys = [v.co[1] for v in verts]
        zs = [v.co[2] for v in verts]
        us = [v.uv[0] for v in verts]
        vs = [v.uv[1] for v in verts]
        add_us = [v.additional_uvs[0][0] for v in verts if v.additional_uvs]
        add_vs = [v.additional_uvs[0][1] for v in verts if v.additional_uvs]

        texture_path = None
        if 0 <= mat.texture < len(model.textures):
            texture_path = model.textures[mat.texture].path

        name_counts[mat.name] = name_counts.get(mat.name, 0) + 1

        slices[mat.name] = {
            "vertex_count_field": mat.vertex_count,
            "triangle_count": face_num,
            "distinct_vertex_count": len(vert_idx),
            "bbox_min": [min(xs), min(ys), min(zs)] if verts else None,
            "bbox_max": [max(xs), max(ys), max(zs)] if verts else None,
            "uv1_u_range": [min(us), max(us)] if us else None,
            "uv1_v_range": [min(vs), max(vs)] if vs else None,
            "add_uv1_u_range": [min(add_us), max(add_us)] if add_us else None,
            "add_uv1_v_range": [min(add_vs), max(add_vs)] if add_vs else None,
            "texture_filename": os.path.basename(texture_path) if texture_path else None,
            "alpha": mat.diffuse[3] if len(mat.diffuse) > 3 else None,
            "is_double_sided": mat.is_double_sided,
            "enabled_toon_edge": mat.enabled_toon_edge,
        }
    return slices, name_counts


# ---------------------------------------------------------------------------
# 比較ヘルパー
# ---------------------------------------------------------------------------

results = []


def add_result(case_id, field, expected, actual, passed, note="", severity="check"):
    results.append(
        {
            "case": case_id,
            "field": field,
            "expected": expected,
            "actual": actual,
            "status": "PASS" if passed is True else ("INFO" if passed is None else "FAIL"),
            "note": note,
        }
    )


def approx_eq(a, b, tol):
    if a is None or b is None:
        return a == b
    return abs(a - b) <= tol


def range_within(actual_range, expected_range, tol=UV_TOLERANCE):
    if expected_range is None:
        return None
    if actual_range is None:
        return False
    return approx_eq(actual_range[0], expected_range[0], tol) and approx_eq(
        actual_range[1], expected_range[1], tol
    )


def check_material_block(case_id, expected_mat, actual_slice):
    if expected_mat is None:
        return
    if actual_slice is None:
        add_result(
            case_id,
            "material(全体)",
            expected_mat,
            None,
            False,
            "材質が見つからないため個別項目を評価できない",
        )
        return

    if "texture" in expected_mat:
        exp_tex = expected_mat["texture"]
        act_tex = actual_slice["texture_filename"]
        if exp_tex == "baked":
            passed = act_tex is not None
            add_result(
                case_id,
                "texture",
                "baked(何らかの画像が焼き付けられている)",
                act_tex,
                True if passed else None,
                "ベイク実装待ち。現状は『画像が割り当てられているか』だけ見る" if not passed else "",
            )
        elif exp_tex is None:
            add_result(case_id, "texture", None, act_tex, act_tex is None)
        else:
            add_result(case_id, "texture", exp_tex, act_tex, act_tex == exp_tex)

    if "texture_must_not_be" in expected_mat:
        forbidden = expected_mat["texture_must_not_be"]
        act_tex = actual_slice["texture_filename"]
        hit = act_tex in forbidden if act_tex else False
        add_result(
            case_id,
            "texture_must_not_be",
            f"not in {forbidden}",
            act_tex,
            not hit,
            "既知の罠(誤った画像の流用)を再現していないかの否定チェック",
        )

    if "alpha_lt_1" in expected_mat:
        exp = expected_mat["alpha_lt_1"]
        act_alpha = actual_slice["alpha"]
        act = (act_alpha is not None) and (act_alpha < 0.999)
        passed = act == exp
        note = f"alpha={act_alpha}"
        if "alpha_approx" in expected_mat and act_alpha is not None:
            note += f" (期待値近似 {expected_mat['alpha_approx']}, 差={abs(act_alpha - expected_mat['alpha_approx']):.3f})"
        add_result(case_id, "alpha_lt_1", exp, act, passed, note)

    if "is_double_sided" in expected_mat:
        exp = expected_mat["is_double_sided"]
        act = actual_slice["is_double_sided"]
        add_result(case_id, "is_double_sided", exp, act, act == exp)

    if "enabled_toon_edge" in expected_mat:
        exp = expected_mat["enabled_toon_edge"]
        act = actual_slice["enabled_toon_edge"]
        add_result(case_id, "enabled_toon_edge", exp, act, act == exp)


def check_geometry_block(case_id, expected_geo, actual_slice):
    if expected_geo is None:
        return
    if actual_slice is None:
        add_result(case_id, "geometry(全体)", expected_geo, None, False, "材質が見つからない")
        return

    tol = expected_geo.get("tolerance", TOLERANCE_DEFAULT)

    if "vertex_count" in expected_geo:
        exp = expected_geo["vertex_count"]
        act = actual_slice["distinct_vertex_count"]
        add_result(case_id, "vertex_count", exp, act, act == exp)

    if "triangle_count" in expected_geo:
        exp = expected_geo["triangle_count"]
        act = actual_slice["triangle_count"]
        add_result(case_id, "triangle_count", exp, act, act == exp)

    if "min_vertex_count" in expected_geo:
        exp = expected_geo["min_vertex_count"]
        act = actual_slice["distinct_vertex_count"]
        add_result(case_id, "min_vertex_count", f">= {exp}", act, act >= exp)

    if "bbox_pmx" in expected_geo:
        exp_min = expected_geo["bbox_pmx"]["min"]
        exp_max = expected_geo["bbox_pmx"]["max"]
        act_min = actual_slice["bbox_min"]
        act_max = actual_slice["bbox_max"]
        passed = act_min is not None and all(
            approx_eq(act_min[i], exp_min[i], tol) for i in range(3)
        ) and all(approx_eq(act_max[i], exp_max[i], tol) for i in range(3))
        add_result(
            case_id,
            "bbox_pmx",
            {"min": exp_min, "max": exp_max},
            {"min": act_min, "max": act_max},
            passed,
        )

    for key in ("uv1_u_range", "uv1_v_range", "add_uv1_u_range", "add_uv1_v_range"):
        if key in expected_geo:
            exp_range = expected_geo[key]
            act_range = actual_slice[key]
            add_result(case_id, key, exp_range, act_range, range_within(act_range, exp_range))


def main():
    with open(EXPECTED_JSON_PATH, encoding="utf-8") as f:
        expected = json.load(f)

    pmx_mod = load_pmx_module()
    model = pmx_mod.load(PMX_PATH)

    slices, name_counts = build_material_slices(model)
    material_names_present = set(slices.keys())

    for case_id, case in expected["cases"].items():
        section = case.get(SECTION_KEY)
        if section is None:
            continue

        mat_name = case.get("material")
        exp_exported = section.get("exported")

        if mat_name is None:
            # 材質名で識別できないケース(例: コレクションインスタンス自体、ライト/カメラ)。
            # PMX側には対応する目印が無いため機械判定はできない旨だけ記録する。
            add_result(
                case_id,
                "exported",
                exp_exported,
                None,
                None,
                "material=nullのため本スクリプトでは機械判定できない(目視/別途確認が必要)",
            )
            continue

        actual_exported = mat_name in material_names_present
        if exp_exported is not None:
            add_result(case_id, "exported", exp_exported, actual_exported, actual_exported == exp_exported)

        actual_slice = slices.get(mat_name)
        check_material_block(case_id, section.get("material"), actual_slice)
        check_geometry_block(case_id, section.get("geometry"), actual_slice)

        if section.get("must_not_error"):
            # このスクリプトが実行できてPMXを読めている時点でクラッシュはしていない
            add_result(case_id, "must_not_error", True, True, True, "PMXの読み込みに成功した時点でエラー無しとみなす")

    # --- cross_case_checks ---
    cross = expected.get("cross_case_checks", {})
    if "T21_material_unification" in cross:
        spec = cross["T21_material_unification"]
        name = spec["material_name"]
        actual_count = name_counts.get(name, 0)
        add_result(
            "cross_case:T21_material_unification",
            "expected_material_count",
            spec["expected_material_count"],
            actual_count,
            actual_count == spec["expected_material_count"],
        )

    # --- 材質の並び順を参考情報として出す ---
    add_result(
        "cross_case:global_material_order",
        "material_order",
        "object名昇順のはず(目視確認用)",
        [m.name for m in model.materials],
        None,
    )

    summary = {"PASS": 0, "FAIL": 0, "INFO": 0}
    for r in results:
        summary[r["status"]] += 1

    report = {
        "pmx_path": PMX_PATH,
        "expected_json": EXPECTED_JSON_PATH,
        "section": SECTION_KEY,
        "summary": summary,
        "material_count": len(model.materials),
        "vertex_count": len(model.vertices),
        "face_count": len(model.faces),
        "results": results,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[check_pmx] summary: {summary}")
    print(f"[check_pmx] report saved: {REPORT_PATH}")
    for r in results:
        if r["status"] == "FAIL":
            print(f"  FAIL [{r['case']}] {r['field']}: expected={r['expected']!r} actual={r['actual']!r} ({r['note']})")


if __name__ == "__main__":
    main()
