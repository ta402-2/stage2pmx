#!/bin/zsh
# -----------------------------------------------------------------------------
# run_tests.sh
# -----------------------------------------------------------------------------
# stage2pmx の統合テスト一式を通しで実行する。
#   1. テスト用ステージ生成          (make_test_stage.py)
#   2. MMD Toolsそのまま書き出し     (baseline_mmdtools.py)  -> baseline/baseline.pmx
#   3. stage2pmxで変換              (stage2pmx/cli.py)      -> tool/test_stage.pmx
#   4. 両方を expected.json と突き合わせて判定 (check_pmx.py)
#   5. check-onlyモードも1回動かしてレポートが出ることを確認
#   6. UIの「PMXに変換」オペレーター(bpy.ops経路)も1回通し、
#      元の.blendが変更されていないことを確認 (test_ui_operator.py)
#   7. 結果一覧表を表示
#
# 使い方:
#   zsh tests/run_tests.sh
#
# 前提:
#   - macOSにはtimeoutコマンドが無いのでここでは使わない。
#   - このスクリプトは利用者のBlender設定を汚さない(--factory-startup必須)。
#   - 生成物は全部作業場所(S2P_SCRATCH、既定は一時フォルダの s2p_scratch/)の s2p_work に置く。リポジトリの中には置かない。
# -----------------------------------------------------------------------------

set -e
set -o pipefail  # "cmd | tee log" のような配管で、cmd側の失敗をちゃんと検知する

BLENDER="/Applications/Blender.app/Contents/MacOS/Blender"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
STAGE2PMX_DIR="$(cd "$SCRIPT_DIR/../stage2pmx" && pwd)"

# 作業場所。S2P_SCRATCH で変えられる(未指定なら一時フォルダの s2p_scratch/)
SCRATCH="${S2P_SCRATCH:-${${TMPDIR:-/tmp}%/}/s2p_scratch}"
MMD_TOOLS_PATH="${S2P_MMD_TOOLS_PATH:-$SCRATCH/blender_mmd_tools}"
WORK_ROOT="${S2P_WORK:-$SCRATCH/s2p_work}"

STAGE_DIR="$WORK_ROOT/test_stage"
BASELINE_DIR="$WORK_ROOT/baseline"
TOOL_DIR="$WORK_ROOT/tool"
CHECK_DIR="$WORK_ROOT/check_only"
GRADE_DIR="$WORK_ROOT/grade"

# baseline/tool/check_onlyの出力は毎回まっさらな状態から作る。
# (ベイク画像の書き出しは「同名ファイルが既にあれば_1を付けて避ける」という
#  重複回避ロジックを持っており、前回実行の残骸が残っていると
#  本来起きないはずの"_1"付きファイル名が生じて誤ってFAIL扱いになる)
rm -rf "$BASELINE_DIR" "$TOOL_DIR" "$CHECK_DIR" "$GRADE_DIR"
mkdir -p "$STAGE_DIR" "$BASELINE_DIR" "$TOOL_DIR" "$CHECK_DIR" "$GRADE_DIR"

STAGE_BLEND="$STAGE_DIR/test_stage.blend"

echo "==================================================================="
echo "[1/6] テスト用ステージ生成"
echo "==================================================================="
"$BLENDER" -b --factory-startup -P "$SCRIPT_DIR/make_test_stage.py" -- "$STAGE_DIR" \
    2>&1 | tee "$WORK_ROOT/make_test_stage.log"

if [[ ! -f "$STAGE_BLEND" ]]; then
    echo "!! test_stage.blend が生成されませんでした" >&2
    exit 1
fi

echo "==================================================================="
echo "[2/6] ベースライン(MMD Toolsそのまま)で書き出し"
echo "==================================================================="
"$BLENDER" -b --factory-startup -P "$SCRIPT_DIR/baseline_mmdtools.py" -- "$STAGE_BLEND" "$BASELINE_DIR" \
    2>&1 | tee "$BASELINE_DIR/baseline.log"

echo "==================================================================="
echo "[3/6] stage2pmx で変換"
echo "==================================================================="
S2P_MMD_TOOLS_PATH="$MMD_TOOLS_PATH" "$BLENDER" -b --factory-startup "$STAGE_BLEND" \
    -P "$STAGE2PMX_DIR/cli.py" -- --out "$TOOL_DIR" \
    2>&1 | tee "$TOOL_DIR/convert.log"

echo "==================================================================="
echo "[4/6] check-onlyモード(読み取り専用診断)の確認"
echo "==================================================================="
"$BLENDER" -b --factory-startup "$STAGE_BLEND" \
    -P "$STAGE2PMX_DIR/cli.py" -- --out "$CHECK_DIR" --check-only \
    2>&1 | tee "$CHECK_DIR/check.log"

if [[ ! -f "$CHECK_DIR/診断レポート.txt" ]]; then
    echo "!! check-onlyモードで診断レポート.txtが生成されませんでした" >&2
    exit 1
fi
echo "  -> OK: $CHECK_DIR/診断レポート.txt"

echo "==================================================================="
echo "[5/6] UIオペレーター経路(bpy.ops.stage2pmx.convert)の確認"
echo "==================================================================="
UI_TEST_DIR="$WORK_ROOT/ui_test"
mkdir -p "$UI_TEST_DIR"
UI_TEST_BLEND="$UI_TEST_DIR/ui_test.blend"
cp "$STAGE_BLEND" "$UI_TEST_BLEND"
rm -rf "$UI_TEST_DIR/textures"
cp -r "$STAGE_DIR/textures" "$UI_TEST_DIR/textures"
rm -rf "$UI_TEST_DIR/out"

# S2P_CHILD_FACTORY_STARTUP=1 は、stage2pmx.convert オペレーターが内部で
# 起動する子プロセスのBlenderにも --factory-startup を付けさせるためのテスト専用
# フラグ(これが無いと、子プロセスは利用者の ~/Library/Application Support/Blender
# の設定・アドオンを読み込んでしまい、「利用者の環境を汚さない/依存しない」という
# テストの前提が崩れる)。
if ! S2P_MMD_TOOLS_PATH="$MMD_TOOLS_PATH" S2P_CHILD_FACTORY_STARTUP=1 "$BLENDER" -b --factory-startup \
    -P "$SCRIPT_DIR/test_ui_operator.py" -- "$UI_TEST_BLEND" "$UI_TEST_DIR/out" \
    2>&1 | tee "$UI_TEST_DIR/ui_test.log"; then
    echo "!! UIオペレーター経路のテストが失敗しました(詳細: $UI_TEST_DIR/ui_test.log)" >&2
    exit 1
fi

echo "==================================================================="
echo "[6/6] 判定 (check_pmx.py)"
echo "==================================================================="

BASELINE_PMX="$BASELINE_DIR/baseline.pmx"
TOOL_PMX="$TOOL_DIR/test_stage.pmx"

"$BLENDER" -b --factory-startup -P "$SCRIPT_DIR/check_pmx.py" -- \
    "$BASELINE_PMX" "$SCRIPT_DIR/expected.json" baseline "$GRADE_DIR/baseline_grade.json" \
    2>&1 | tee "$GRADE_DIR/baseline_grade.log"

"$BLENDER" -b --factory-startup -P "$SCRIPT_DIR/check_pmx.py" -- \
    "$TOOL_PMX" "$SCRIPT_DIR/expected.json" stage2pmx "$GRADE_DIR/tool_grade.json" \
    2>&1 | tee "$GRADE_DIR/tool_grade.log"

echo "==================================================================="
echo " 結果一覧"
echo "==================================================================="
python3 - "$GRADE_DIR/baseline_grade.json" "$GRADE_DIR/tool_grade.json" <<'PYEOF'
import json
import sys

baseline_path, tool_path = sys.argv[1], sys.argv[2]

for label, path in (("baseline(MMD Toolsそのまま)", baseline_path), ("stage2pmx", tool_path)):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    print(f"--- {label} ---")
    print(f"  材質数={d['material_count']} 頂点数={d['vertex_count']} 面数={d['face_count']}")
    print(f"  summary: {d['summary']}")
    fails = [r for r in d["results"] if r["status"] == "FAIL"]
    if fails:
        print("  FAIL一覧:")
        for r in fails:
            print(f"    [{r['case']}] {r['field']}: expected={r['expected']!r} actual={r['actual']!r} ({r['note']})")
    print()

tool_summary = json.load(open(tool_path, encoding="utf-8"))["summary"]
if tool_summary["FAIL"] == 0:
    print("=== stage2pmx: 全項目 PASS (FAILなし) ===")
    sys.exit(0)
else:
    print(f"=== stage2pmx: FAILが{tool_summary['FAIL']}件残っています ===")
    sys.exit(1)
PYEOF
