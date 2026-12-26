#!/bin/zsh
# -----------------------------------------------------------------------------
# run_tests_v2.sh  --  stage2pmx v0.2 の総合テスト(1コマンドで全部)
# -----------------------------------------------------------------------------
#   zsh tests/run_tests_v2.sh            # 全部(重いステージ・100万頂点を含む。数分)
#   zsh tests/run_tests_v2.sh --quick    # 重いステージと PMX 入出力の100万頂点テストを省く
#   zsh tests/run_tests_v2.sh --keep     # 前回の作業フォルダを消さない(シーン生成も省略はしない)
#   zsh tests/run_tests_v2.sh --heavy    # 複雑ステージのうち一番重いフェス会場(2,500オブジェクト・約360万頂点。生成・変換・判定で数分)も回す
#   zsh tests/run_tests_v2.sh --gui      # 画面付きの Blender で、実際のボタン操作(進み具合・Esc・二重起動・プレビュー中の Esc)も試す(ウィンドウが開く)
#   S2P_NO_ORACLE=1 zsh tests/run_tests_v2.sh   # MMD Tools のソースが手元に無いときだけ。MMD Tools と突き合わせる項目と v0.1 との差分テストは「未実施」になり
#                                                # (合格にはならず)、一覧表の最後にも「答え合わせ未実施」と出る。ほかの項目は全部回る
#
# 何をするか(上から順に。失敗しても最後まで走り、最後に一覧表と終了コードを出す):
#   00 静的点検        static_checks.py      MMD Tools に触れていない/構文(3.11)/古いAPI/バージョン/拡張機能の検証
#   01 シーン生成      make_test_stage.py(28ケース)/ make_realistic_stage.py(ライブ会場)/ make_big_stage.py(100万頂点超)/
#                      make_stress_stage.py(オブジェクト2000個・ベイク200回)/
#                      make_edge_stage.py(何も無い・ライトだけ・全部隠れている・面が無い・同名の別画像や変な名前)/
#                      make_review_stage.py(レビューで見つかった問題の回帰テスト用: 複数スロットのベイク・材質名の重複・予約名の画像・
#                      ガラス/ボリューム・空の土台のインスタンス・リンク切れ・極小スケール・極端な座標・壊れた画像)
#                      + 初見ステージ3つ(tests/blind/make_shrine.py 神社・make_live.py ライブ会場・make_room.py 教室。各70〜120個の出るべき物。
#                        パーティクル・GN・コレクションインスタンス・別ファイルからのリンク・プロシージャル材質・カメラ/ライトを含む)
#   02 判定の判定      selftest_checker.py   判定スクリプト自身が、壊した出力(約70種)を見逃さないか
#   03 PMX入出力       test_pmx_io.py        本体の writer/reader のテスト
#   04 v0.1 オラクル   v0.1(MMD Tools 経由・113項目合格済み)で test_stage を変換(差分テストの答え)
#   05 v0.2 変換+判定  test_stage(既定/隠したもの込み/ボーン・モーフ無し/ベイク無し/sRGB/スケール/コレクション単位)、
#                      チェックだけ、再実行(同じ出力先へ2回)、既定の出力先、realistic、big(+分割)、変なシーン(edge)
#                      (ほか --bake-size 256 / --model-name(日本語+空白)/ --bake-lighting)
#                      + プレビュー画像(変換前/変換後/比較。check_preview.py)+ レビュー指摘の回帰テスト(check_review_cases.py)
#                      + 異常系・再実行・プレビューの失敗(check_robust_cli.py: 書けない出力先・元画像の保護・手直しされた PMX の退避・時間切れ ほか)
#                      + 初見ステージ3つ(blind_shrine / blind_live / blind_room): 変換 → blind/eval_*.py が PMX を自分で読み直して判定
#                        (出るべき物が全部入っているか・出てはいけない物が無いか・見た目が合っているか)→ check_blind.py が合否にする。
#                        「パーツごとに手作業せず、1発で全部 PMX になるか」の確認
#                      + 複雑ステージ(tests/blind_complex/: 劇場 theater・寄せ集め kitbash・フェス会場 festival[--heavy のときだけ])
#                        複数シーン・ビューレイヤー・ヘアカーブ・ホールドアウト・2コレクション所属・EXR/16bit/TGA 画像・リンク元の同名オブジェクト・
#                        影を落とさない設定・数千オブジェクトなど。blind_complex/eval_*.py が判定し、check_blind.py が合否にする(B01〜B14)
#                      → すべて --factory-startup・MMD Tools なし(「毒入り」mmd_tools を sys.path に置いて、触れたら失敗させる)
#   06 差分テスト      diff_vs_v01.py        v0.1 との材質ごとの比較(+ selftest_diff.py: 差分テスト自身が壊れた出力を検出できるか)
#                      + ドラッグ＆ドロップ版(check_launchers.py: .bat の構造・.command の実行・同梱コピーの一致)
#   07 UI経路          test_ui_operator_v2.py  ボタン操作(一時コピー→別プロセス)。元の .blend が不変・二重起動・失敗時のログ・一時フォルダの掃除
#                      (--gui のとき test_ui_gui.py: 画面付きでモーダル・Esc・孫プロセスまで止まるか)
#   08 一覧表          summarize_tests_v2.py   結果・速度・メモリの表と終了コード
#
# 前提:
#   - macOS(timeout コマンドは使わない)。Blender は S2P_BLENDER で差し替え可(既定 /Applications/Blender.app)。
#     S2P_PKG でテスト対象のパッケージ、S2P_WORK で作業フォルダを差し替え可(mutate_package.py が使う)。
#   - 生成物は全部、作業場所(S2P_SCRATCH、既定は一時フォルダの s2p_scratch/)の s2p_v02/ の下。リポジトリの中にはゴミを置かない
#     (終わりに __pycache__ も消す)。利用者の Blender 設定フォルダには何も書かない。
#   - MMD Tools(答え合わせ専用)は S2P_MMD_TOOLS_PATH で場所を変えられる。
# -----------------------------------------------------------------------------

setopt NO_UNSET 2>/dev/null
zmodload zsh/datetime

BLENDER="${S2P_BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}"
SCRIPT_DIR="${0:A:h}"
ROOT="${SCRIPT_DIR:h}"
PKG="${S2P_PKG:-$ROOT/stage2pmx}"      # テスト対象のパッケージ。mutate_package.py が壊したコピーを指すために差し替えられる
# cli.py を直接動かすときの環境(本体の child_env と同じ): パッケージの親を PYTHONPATH に入れ、--python-use-system-env を付ける
CHILD_ENV=(PYTHONPATH="${PKG:h}" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1)
# テストの判定は日本語の文面を前提にしている。本体は英語が既定なので、S2P_LANG=ja で日本語モードにして回す(英語モードは conv lang_en で別に確かめる)
export S2P_LANG=ja
V01_PKG="$SCRIPT_DIR/oracle_v01/stage2pmx"
POISON="$SCRIPT_DIR/poison"
# 作業場所。S2P_SCRATCH で変えられる。未指定のときは、一時フォルダの下の s2p_scratch/(再起動で消えてよい場所)
SCRATCH="${S2P_SCRATCH:-${${TMPDIR:-/tmp}%/}/s2p_scratch}"
export S2P_MMD_TOOLS_PATH="${S2P_MMD_TOOLS_PATH:-$SCRATCH/blender_mmd_tools}"
WORK="${S2P_WORK:-$SCRATCH/s2p_v02}"
export S2P_SCRATCH="$SCRATCH" S2P_WORK="$WORK"
SCENES="$WORK/scenes"
V01="$WORK/v01"
V02="$WORK/v02"
GRADE="$WORK/grade"
LOGS="$WORK/logs"
STEPS_TSV="$WORK/steps.tsv"

QUICK=0
KEEP=0
GUI=0
HEAVY=0
for a in "$@"; do
    case "$a" in
        --heavy) HEAVY=1 ;;
        --quick) QUICK=1 ;;
        --keep) KEEP=1 ;;
        --gui) GUI=1 ;;
        -h|--help) sed -n 2,40p "$0"; exit 0 ;;
        *) echo "不明な引数: $a" >&2; exit 2 ;;
    esac
done

# 答え合わせ用の MMD Tools のソース。フォルダだけ残って中身が消えている場合(一時フォルダの掃除など)も『無い』として扱う
NO_ORACLE=0
if [[ "${S2P_NO_ORACLE:-0}" == "1" ]]; then
    NO_ORACLE=1
    export S2P_NO_ORACLE=1
    echo "!!! S2P_NO_ORACLE=1: MMD Tools の答え合わせを使わずに回します。MMD Tools と突き合わせる項目は『未実施(SKIP)』になり、" >&2
    echo "!!! v0.1(MMD Tools 経由)との差分テストも省かれます。最後の一覧表にも『答え合わせ未実施』と出ます。" >&2
elif [[ ! -f "$S2P_MMD_TOOLS_PATH/mmd_tools/core/pmx/__init__.py" ]]; then
    echo "MMD Tools のソースが見つかりません: $S2P_MMD_TOOLS_PATH/mmd_tools/core/pmx/__init__.py" >&2
    echo "  これは答え合わせ(オラクル)専用です。stage2pmx 本体は MMD Tools を一切使いません。" >&2
    echo "  https://github.com/MMD-Blender/blender_mmd_tools の v4.5.14 を展開して、" >&2
    echo "  S2P_MMD_TOOLS_PATH=<blender_mmd_tools フォルダ(中に mmd_tools/ がある)> を付けて実行してください。" >&2
    echo "  ソースを用意できないときだけ、S2P_NO_ORACLE=1 を付けると、MMD Tools を使う項目を『未実施』にして残りを回せます(合格扱いにはなりません)。" >&2
    exit 2
fi

if [[ ! -x "$BLENDER" ]]; then
    echo "Blender が見つかりません: $BLENDER" >&2
    exit 2
fi

cleanup_pyc() {
    find "$SCRIPT_DIR" "$PKG" -name "__pycache__" -type d -prune -exec rm -rf {} + 2>/dev/null
    find "$SCRIPT_DIR" "$PKG" -name "*.pyc" -delete 2>/dev/null
    find "$SCENES" -name "*.blend1" -delete 2>/dev/null
}
trap cleanup_pyc EXIT

if [[ $KEEP -eq 0 ]]; then
    rm -rf "$SCENES" "$V01" "$V02" "$GRADE" "$LOGS" "$WORK/selftest" "$WORK/selftest_diff" "$WORK/ui" "$WORK/pmx_io" "$WORK/default_out" "$WORK/robust" "$WORK/launcher" "$WORK/steps.tsv"
fi
mkdir -p "$SCENES" "$V01" "$V02" "$GRADE" "$LOGS"
: > "$STEPS_TSV"
cleanup_pyc

# --- 道具 ----------------------------------------------------------------------
# step <名前> <種別: run|grade:<json>> <コマンド...> : 実行して、終了コードと秒数を steps.tsv に残す(失敗しても続行)
step() {
    local name="$1" grade="$2"
    shift 2
    local t0=$EPOCHREALTIME
    printf "%-34s ... " "[$name]"
    ( cd /tmp && "$@" ) > "$LOGS/$name.log" 2>&1
    local rc=$?
    local t1=$EPOCHREALTIME
    local sec=$(printf "%.1f" $(( t1 - t0 )))
    printf "%s\t%s\t%s\t%s\n" "$name" "$rc" "$sec" "$grade" >> "$STEPS_TSV"
    if [[ $rc -eq 0 ]]; then echo "OK   (${sec}s)"; else echo "NG   (${sec}s)  ← $LOGS/$name.log"; fi
    return $rc
}
skip_step() {
    printf "%-34s ... SKIP (%s)\n" "[$1]" "$2"
    printf "%s\t%s\t%s\t%s\n" "$1" "SKIP" "0" "-" >> "$STEPS_TSV"
}

# 答え合わせ側(MMD Tools を読んでよい)
blender_clean() { "$BLENDER" -b --factory-startup "$@"; }
# v0.2 本体側(MMD Tools に触れたら即失敗する「毒入り」を BLENDER_USER_SCRIPTS 経由で sys.path に置く)
blender_v02() { BLENDER_USER_SCRIPTS="$POISON" "$BLENDER" -b --factory-startup "$@"; }

# conv <名前> <.blend> <出力先> [cli の追加引数...] : v0.2 の変換(時間とメモリも logs/<名前>.time に残す)
conv() {
    local name="$1" blend="$2" out="$3"
    shift 3
    rm -rf "$out"
    step "conv_$name" "-" /usr/bin/time -l -o "$LOGS/conv_$name.time" env "${CHILD_ENV[@]}" BLENDER_USER_SCRIPTS="$POISON" "$BLENDER" -b --factory-startup --python-use-system-env "$blend" --python-exit-code 1 -P "$PKG/cli.py" -- --out "$out" "$@"
}

# chk <名前> <scene> <出力先> <.blend> [追加引数...] : check_pmx_v2.py
chk() {
    local name="$1" scene="$2" out="$3" blend="$4"
    shift 4
    if [[ ! -f "$out/report.json" ]]; then skip_step "chk_$name" "変換結果が無い"; return 1; fi
    step "chk_$name" "grade:$GRADE/chk_$name.json" blender_clean -P "$SCRIPT_DIR/check_pmx_v2.py" -- --scene "$scene" --out-dir "$out" --blend "$blend" --grade "$GRADE/chk_$name.json" --require-a-reader "$@"
}

echo "==================================================================="
echo " stage2pmx v0.2 総合テスト   作業フォルダ: $WORK"
echo "==================================================================="

# --- 00 静的点検 --------------------------------------------------------------
step static_checks "grade:$GRADE/static.json" blender_clean -P "$SCRIPT_DIR/static_checks.py" -- "$PKG" --grade "$GRADE/static.json"

# --- 01 シーン生成 -------------------------------------------------------------
step scene_test_stage "-" blender_clean -P "$SCRIPT_DIR/make_test_stage.py" -- "$SCENES/test_stage"
step scene_realistic "-" blender_clean -P "$SCRIPT_DIR/make_realistic_stage.py" -- "$SCENES/realistic"
if [[ $QUICK -eq 0 ]]; then
    step scene_big "-" blender_clean -P "$SCRIPT_DIR/make_big_stage.py" -- "$SCENES/big"
    step scene_stress "-" blender_clean -P "$SCRIPT_DIR/make_stress_stage.py" -- "$SCENES/stress"
else
    skip_step scene_big "--quick"
    skip_step scene_stress "--quick"
fi
step scene_edge "-" blender_clean -P "$SCRIPT_DIR/make_edge_stage.py" -- "$SCENES/edge"
step scene_review "-" blender_clean -P "$SCRIPT_DIR/make_review_stage.py" -- "$SCENES/review"
# 初見ステージ(神社・ライブ会場・教室)。manifest.json(正解表)も一緒に作られる
for n in shrine live room; do
    step "scene_blind_$n" "-" blender_clean -P "$SCRIPT_DIR/blind/make_$n.py" -- "$SCENES/blind/$n"
done
# 複雑ステージ(劇場・寄せ集め・フェス会場)。manifest.json(正解表)も一緒に作られる。フェス会場(2,500 オブジェクト)は --heavy のときだけ
for n in theater kitbash; do
    step "scene_complex_$n" "-" blender_clean -P "$SCRIPT_DIR/blind_complex/make_$n.py" -- "$SCENES/complex/$n"
done
if [[ $HEAVY -eq 1 ]]; then
    step scene_complex_festival "-" blender_clean -P "$SCRIPT_DIR/blind_complex/make_festival.py" -- "$SCENES/complex/festival"
else
    skip_step scene_complex_festival "--heavy を付けたときだけ(2,500 オブジェクト・約360万頂点)"
fi
find "$SCENES" -name "*.blend1" -delete 2>/dev/null
TS="$SCENES/test_stage/test_stage.blend"
RS="$SCENES/realistic/realistic_stage.blend"
BG="$SCENES/big/big_stage.blend"
SS="$SCENES/stress/stress_bake.blend"
shasum -a 256 "$TS" "$RS" $( [[ -f "$BG" ]] && echo "$BG" ) $( [[ -f "$SS" ]] && echo "$SS" ) "$SCENES"/edge/*.blend "$SCENES"/review/*/*.blend "$SCENES"/blind/*/*.blend "$SCENES"/complex/*/*.blend > "$WORK/scenes_sha_before.txt" 2>/dev/null
TS_SHA=$(shasum -a 256 "$TS" | cut -d' ' -f1)

# --- 02 判定の判定 ---------------------------------------------------------------
step selftest_checker "-" blender_clean -P "$SCRIPT_DIR/selftest_checker.py" -- "$WORK/selftest"

# --- 04 v0.1 オラクル(先に作る: 03 の A のテストも v0.1 の PMX を使う) ------------------
rm -rf "$V01/test_stage"; mkdir -p "$V01/test_stage"
if [[ $NO_ORACLE -eq 0 ]]; then
    step oracle_v01_test_stage "-" env S2P_MMD_TOOLS_PATH="$S2P_MMD_TOOLS_PATH" "$BLENDER" -b --factory-startup "$TS" -P "$V01_PKG/cli.py" -- --out "$V01/test_stage"
else
    skip_step oracle_v01_test_stage "S2P_NO_ORACLE=1(v0.1 は MMD Tools 経由なので作れない。v0.1 との差分テストも省く)"
fi

# --- 03 PMX 入出力(本体の reader/writer) ----------------------------------------------------------
if [[ $QUICK -eq 0 ]]; then
    step test_pmx_io "grade:$GRADE/pmx_io.json" blender_clean -P "$SCRIPT_DIR/test_pmx_io.py" -- --out "$GRADE/pmx_io.json" --work "$WORK/pmx_io"
else
    step test_pmx_io "grade:$GRADE/pmx_io.json" blender_clean -P "$SCRIPT_DIR/test_pmx_io.py" -- --out "$GRADE/pmx_io.json" --work "$WORK/pmx_io" --no-big
fi

# --- 05 v0.2 変換 + 判定 -----------------------------------------------------------
# test_stage(既定。プレビューも作らせる)
conv test_stage "$TS" "$V02/test_stage"
chk test_stage test_stage "$V02/test_stage" "$TS"
# プレビュー画像(変換前/変換後/比較)の中身: 3枚・大きさ・一色でない・形が重なる(座標/向きの戻し方が合っている)・カメラの計算
step chk_preview_test_stage "grade:$GRADE/preview_test_stage.json" blender_clean -P "$SCRIPT_DIR/check_preview.py" -- --out-dir "$V02/test_stage" --grade "$GRADE/preview_test_stage.json"
# オプション違い
conv opt_hidden "$TS" "$V02/opt_hidden" --no-preview --include-hidden
chk opt_hidden test_stage "$V02/opt_hidden" "$TS" --options '{"include_hidden": true}'
conv opt_nopart "$TS" "$V02/opt_nopart" --no-preview --no-part-bones --no-part-morphs
chk opt_nopart test_stage "$V02/opt_nopart" "$TS" --options '{"part_bones": false, "part_morphs": false}'
conv opt_nobones "$TS" "$V02/opt_nobones" --no-preview --no-part-bones
chk opt_nobones test_stage "$V02/opt_nobones" "$TS" --options '{"part_bones": false}'
conv opt_nomorph "$TS" "$V02/opt_nomorph" --no-preview --no-part-morphs
chk opt_nomorph test_stage "$V02/opt_nomorph" "$TS" --options '{"part_morphs": false}'
conv opt_nobake "$TS" "$V02/opt_nobake" --no-preview --no-bake
chk opt_nobake test_stage "$V02/opt_nobake" "$TS" --options '{"bake": false}'
conv opt_linear "$TS" "$V02/opt_linear" --no-preview --flat-linear
chk opt_linear test_stage "$V02/opt_linear" "$TS" --options '{"flat_srgb": false}'
conv opt_srgb_legacy "$TS" "$V02/opt_srgb_legacy" --no-preview --flat-srgb
chk opt_srgb_legacy test_stage "$V02/opt_srgb_legacy" "$TS" --options '{"flat_srgb": true}'
conv opt_scale10 "$TS" "$V02/opt_scale10" --no-preview --scale 10
chk opt_scale10 test_stage "$V02/opt_scale10" "$TS" --options '{"scale": 10}'
conv opt_collection "$TS" "$V02/opt_collection" --no-preview --part-group collection
chk opt_collection test_stage "$V02/opt_collection" "$TS" --options '{"part_group": "collection"}'
conv opt_bake256 "$TS" "$V02/opt_bake256" --no-preview --bake-size 256
# 英語モード(公式 Extensions の既定)。ファイル名とレポートが英語になること
conv lang_en "$TS" "$V02/lang_en" --lang en
step chk_lang_en "grade:$GRADE/chk_lang_en.json" blender_clean -P "$SCRIPT_DIR/check_lang_en.py" -- --out-dir "$V02/lang_en" --grade "$GRADE/chk_lang_en.json"
chk opt_bake256 test_stage "$V02/opt_bake256" "$TS" --options '{"bake_size": 256}'
# 大きいオブジェクトほどベイク画像を自動で大きくする(--bake-detail)。専用の小さなシーン(床 40m・壁 20m・箱 1m)
step scene_bake_detail "-" blender_clean -P "$SCRIPT_DIR/make_bake_detail_stage.py" -- "$SCENES/bake_detail"
conv bake_detail "$SCENES/bake_detail/bake_detail.blend" "$V02/bake_detail" --no-preview
conv bake_detail0 "$SCENES/bake_detail/bake_detail.blend" "$V02/bake_detail0" --no-preview --bake-detail 0
step chk_bake_detail "grade:$GRADE/chk_bake_detail.json" blender_clean -P "$SCRIPT_DIR/check_bake_detail.py" -- --out-dir "$V02/bake_detail" --out-dir0 "$V02/bake_detail0" --grade "$GRADE/chk_bake_detail.json"
conv opt_name "$TS" "$V02/opt_name" --no-preview --model-name "テスト ステージ_01"
if [[ -f "$V02/opt_name/テスト ステージ_01.pmx" ]]; then
    printf "%-34s ... OK   (--model-name の名前で PMX が出来た)\n" "[opt_name_file]"
    printf "%s\t%s\t%s\t%s\n" "opt_name_file" "0" "0" "-" >> "$STEPS_TSV"
else
    printf "%-34s ... NG   (--model-name 'テスト ステージ_01' の PMX が出来ていない: %s)\n" "[opt_name_file]" "$(ls $V02/opt_name 2>/dev/null | tr '\n' ' ')"
    printf "%s\t%s\t%s\t%s\n" "opt_name_file" "1" "0" "-" >> "$STEPS_TSV"
fi
chk opt_name test_stage "$V02/opt_name" "$TS"
if [[ $QUICK -eq 0 ]]; then
    # 実験的オプション(光と影も焼き込む)。重いので --quick では省く
    conv opt_bakelight "$TS" "$V02/opt_bakelight" --no-preview --bake-lighting
    chk opt_bakelight test_stage "$V02/opt_bakelight" "$TS" --options '{"bake_lighting": true}'
else
    skip_step conv_opt_bakelight "--quick"
fi

# チェックだけ(読み取り専用。本変換の予告になっているか)
conv check_only "$TS" "$V02/check_only" --no-preview --check-only
if [[ -f "$V02/check_only/report.json" && -f "$V02/test_stage/report.json" ]]; then
    step check_only_compare "grade:$GRADE/check_only.json" python3 "$SCRIPT_DIR/check_check_only.py" --check-dir "$V02/check_only" --convert-dir "$V02/test_stage" --blend "$TS" --sha-before "$TS_SHA" --grade "$GRADE/check_only.json"
else
    skip_step check_only_compare "変換結果が無い"
fi

# 再実行(同じ出力先へ2回 / 新しい出力先へ1回): ゴミが増えず、結果が同じ
conv rerun_1 "$TS" "$V02/rerun" --no-preview
if [[ -f "$V02/rerun/report.json" ]]; then
    rm -rf "$V02/rerun_first"; cp -R "$V02/rerun" "$V02/rerun_first"
    step conv_rerun_2 "-" env "${CHILD_ENV[@]}" BLENDER_USER_SCRIPTS="$POISON" "$BLENDER" -b --factory-startup --python-use-system-env "$TS" --python-exit-code 1 -P "$PKG/cli.py" -- --out "$V02/rerun" --no-preview
    conv rerun_fresh "$TS" "$V02/rerun_fresh" --no-preview
    step check_rerun "grade:$GRADE/rerun.json" python3 "$SCRIPT_DIR/check_rerun.py" --first "$V02/rerun_first" --second "$V02/rerun" --fresh "$V02/rerun_fresh" --grade "$GRADE/rerun.json"
else
    skip_step check_rerun "変換結果が無い"
fi

# 既定の出力先(--out 無し → .blend と同じ場所の「<名前>_PMX」)
rm -rf "$WORK/default_out"; mkdir -p "$WORK/default_out/in"
cp "$TS" "$WORK/default_out/in/ds.blend"; cp -R "$SCENES/test_stage/textures" "$WORK/default_out/in/textures"
step conv_default_outdir "-" env "${CHILD_ENV[@]}" BLENDER_USER_SCRIPTS="$POISON" "$BLENDER" -b --factory-startup --python-use-system-env "$WORK/default_out/in/ds.blend" --python-exit-code 1 -P "$PKG/cli.py" -- --no-preview
if [[ -f "$WORK/default_out/in/ds_PMX/ds.pmx" && -f "$WORK/default_out/in/ds_PMX/report.json" && -f "$WORK/default_out/in/ds_PMX/変換レポート.txt" ]]; then
    printf "%-34s ... OK   (既定の出力先 ds_PMX/ds.pmx あり)\n" "[default_outdir_layout]"
    printf "%s\t%s\t%s\t%s\n" "default_outdir_layout" "0" "0" "-" >> "$STEPS_TSV"
    chk default_outdir test_stage "$WORK/default_out/in/ds_PMX" "$WORK/default_out/in/ds.blend"
else
    printf "%-34s ... NG   (.blend の隣に ds_PMX/ds.pmx・report.json・変換レポート.txt が出来ていない)\n" "[default_outdir_layout]"
    printf "%s\t%s\t%s\t%s\n" "default_outdir_layout" "1" "0" "-" >> "$STEPS_TSV"
fi

# ドラッグ＆ドロップ版(PMX変換.bat / PMX変換.command): 構造の点検(.bat は Mac では動かせないので構造だけ。Windows 実機での確認は README_使い方.md を参照)と、.command を空白・日本語・括弧を含む場所の
# .blend で実際に動かす(成功/失敗の混在・入力なし・Blender の場所違い・オプション・端末への入力)。同梱の stage2pmx が本体と同一かも見る。
# S2P_PKG で本体を差し替えている間(変異テスト)は、同梱コピーを試しても意味が無いので省く。
DD="$ROOT/ドラッグ＆ドロップ版"
if [[ "$PKG" == "$ROOT/stage2pmx" && -d "$DD" ]]; then
    step launchers "grade:$GRADE/launchers.json" blender_clean -P "$SCRIPT_DIR/check_launchers.py" -- --dd-dir "$DD" --ref-pkg "$PKG" --work "$WORK/launcher" --blend "$TS" --textures "$SCENES/test_stage/textures" --blender "$BLENDER" --poison "$POISON" --grade "$GRADE/launchers.json"
    # 配布版で出来た PMX を、本体と同じ深い判定(chk)にもかける
    LDIR="$WORK/launcher/入力 フォルダ"
    if [[ -f "$LDIR/ス テージ_PMX/ス テージ.pmx" ]]; then
        chk launcher test_stage "$LDIR/ス テージ_PMX" "$LDIR/ス テージ.blend"
    else
        printf "%-34s ... NG   (配布版で %s が出来ていない)\n" "[launcher_output]" "ス テージ_PMX/ス テージ.pmx"
        printf "%s\t%s\t%s\t%s\n" "launcher_output" "1" "0" "-" >> "$STEPS_TSV"
    fi
else
    skip_step launchers "S2P_PKG 差し替え中か、ドラッグ＆ドロップ版/ が無い"
fi

# realistic(ライブ会場)
conv realistic "$RS" "$V02/realistic" --no-preview
chk realistic realistic "$V02/realistic" "$RS"
# realistic(約190オブジェクト・122材質)のプレビュー。時間もここで見る(conv_realistic_preview)
conv realistic_preview "$RS" "$V02/realistic_preview"
step chk_preview_realistic "grade:$GRADE/preview_realistic.json" blender_clean -P "$SCRIPT_DIR/check_preview.py" -- --out-dir "$V02/realistic_preview" --grade "$GRADE/preview_realistic.json"

# 初見ステージ(神社・ライブ会場・教室): 既定の設定のまま「1回の変換」で、全部が正しく PMX になるか。プレビューも作らせる。
#   blind/eval_*.py が、report.json の自己申告に頼らず PMX を自分で読み直して判定し、check_blind.py が合否にする
for n in shrine live room; do
    BD="$SCENES/blind/$n"
    conv "blind_$n" "$BD/$n.blend" "$V02/blind_$n"
    PM="$V02/blind_$n/$n.pmx"
    if [[ -f "$PM" && -f "$V02/blind_$n/report.json" ]]; then
        case "$n" in
            shrine) EV_ARGS=(--manifest "$BD/manifest.json" --pmx "$PM" --report "$V02/blind_$n/report.json" --mmd-tools "$S2P_MMD_TOOLS_PATH") ;;
            live)   EV_ARGS=(--manifest "$BD/manifest.json" --pmx "$PM" --report "$V02/blind_$n/report.json" --label "$n" --mmd-tools "$S2P_MMD_TOOLS_PATH") ;;
            room)   EV_ARGS=(--manifest "$BD/manifest.json" --pmx "$PM" --report "$V02/blind_$n/report.json" --blend-dir "$BD" --label "$n") ;;
        esac
        step "eval_blind_$n" "-" blender_clean "$BD/$n.blend" --python-exit-code 1 -P "$SCRIPT_DIR/blind/eval_$n.py" -- "${EV_ARGS[@]}" --out "$GRADE/eval_blind_$n.json"
        step "chk_blind_$n" "grade:$GRADE/chk_blind_$n.json" blender_clean -P "$SCRIPT_DIR/check_blind.py" -- --stage "$n" --eval "$GRADE/eval_blind_$n.json" --report "$V02/blind_$n/report.json" --grade "$GRADE/chk_blind_$n.json"
        step "chk_preview_blind_$n" "grade:$GRADE/preview_blind_$n.json" blender_clean -P "$SCRIPT_DIR/check_preview.py" -- --out-dir "$V02/blind_$n" --grade "$GRADE/preview_blind_$n.json" --min-iou 0.5
    else
        skip_step "eval_blind_$n" "変換結果が無い"
        skip_step "chk_blind_$n" "変換結果が無い"
    fi
done

# 複雑ステージ(劇場・寄せ集め・フェス会場): 既定の設定のまま「1回の変換」。blind_complex/eval_*.py が PMX を自分で読み直して判定し、check_blind.py が合否にする。
#   ヘアカーブがメッシュで入る・ホールドアウトを入れない・2コレクション所属の物・EXR/16bit 画像・同名のリンク元・影を落とさない設定・パーツが1つに潰れない ほか
COMPLEX_LIST=(theater kitbash)
[[ $HEAVY -eq 1 ]] && COMPLEX_LIST+=(festival)
for n in $COMPLEX_LIST; do
    CD="$SCENES/complex/$n"
    conv "complex_$n" "$CD/$n.blend" "$V02/complex_$n"
    PM="$V02/complex_$n/$n.pmx"
    if [[ -f "$PM" && -f "$V02/complex_$n/report.json" ]]; then
        EV_ARGS=(--manifest "$CD/manifest.json" --pmx "$PM" --report "$V02/complex_$n/report.json" --label "$n")
        [[ $NO_ORACLE -eq 0 ]] && EV_ARGS+=(--mmd-tools "$S2P_MMD_TOOLS_PATH")
        step "eval_complex_$n" "-" blender_clean "$CD/$n.blend" --python-exit-code 1 -P "$SCRIPT_DIR/blind_complex/eval_$n.py" -- "${EV_ARGS[@]}" --out "$GRADE/eval_complex_$n.json"
        step "chk_complex_$n" "grade:$GRADE/chk_complex_$n.json" blender_clean -P "$SCRIPT_DIR/check_blind.py" -- --stage "$n" --eval "$GRADE/eval_complex_$n.json" --report "$V02/complex_$n/report.json" --grade "$GRADE/chk_complex_$n.json"
        PV_EXTRA=()
        [[ "$n" == "kitbash" ]] && PV_EXTRA=(--skip-bg-check)     # 発光する空のドームが背景を覆うので、背景色は揃わない(PMX に発光は無い)
        [[ "$n" == "theater" ]] && PV_EXTRA=(--bg-tol 0.06)       # 壁で囲まれた劇場。絵の縁が壁の模様(ベイクした平均色)になるので、背景色が少しずれる(4.2 で 0.03 ちょうど)
        step "chk_preview_complex_$n" "grade:$GRADE/preview_complex_$n.json" blender_clean -P "$SCRIPT_DIR/check_preview.py" -- --out-dir "$V02/complex_$n" --grade "$GRADE/preview_complex_$n.json" --min-iou 0.5 "${PV_EXTRA[@]}"
    else
        skip_step "eval_complex_$n" "変換結果が無い"
        skip_step "chk_complex_$n" "変換結果が無い"
    fi
done

# レポート(変換レポート.txt)の組み立て: 手作業が先頭・同じ種類の行は畳む・チェックだけの文面(実際の report.json も使う)
step test_report_text "-" blender_clean -P "$SCRIPT_DIR/test_report_text.py" -- "$V02/test_stage/report.json" "$V02/realistic/report.json" "$V02/big/report.json"

# 変なシーン: 何も無い/ライトだけ/全部隠れている/面が無い → 落ちずに日本語で説明が残る(終了コードは 0 でも 1 でもよい)
edge_cli() {
    local n="$1"
    rm -rf "$V02/$n"
    env "${CHILD_ENV[@]}" BLENDER_USER_SCRIPTS="$POISON" "$BLENDER" -b --factory-startup --python-use-system-env "$SCENES/edge/$n.blend" --python-exit-code 1 -P "$PKG/cli.py" -- --out "$V02/$n" --no-preview
    echo $? > "$LOGS/edge_$n.rc"
    return 0
}
for n in edge_empty edge_lights_only edge_hidden_only edge_wire_only; do
    step "edge_conv_$n" "-" edge_cli "$n"
    step "edge_check_$n" "grade:$GRADE/edge_$n.json" python3 "$SCRIPT_DIR/check_edge_cases.py" --name "$n" --out "$V02/$n" --log "$LOGS/edge_conv_$n.log" --rc "$(cat $LOGS/edge_$n.rc 2>/dev/null || echo 99)" --grade "$GRADE/edge_$n.json"
done
# 同名の別画像・変な名前・大文字拡張子・TGA/BMP・日本語フォルダ(通常のステージと同じ判定をかける)
conv edge_names "$SCENES/edge/edge_names.blend" "$V02/edge_names" --no-preview
chk edge_names realistic "$V02/edge_names" "$SCENES/edge/edge_names.blend" --manifest "$SCENES/edge/edge_names.manifest.json"

# レビュー指摘の回帰テスト(複数スロットのベイクが真っ黒にならない / 材質名の重複 / 予約名の画像 / ガラス・ボリューム /
# 空の土台のインスタンス・レンダー無効の仮の形 / リンク切れ / 極小スケール / 極端な座標 / 壊れた画像)
for n in rv_multislot rv_names rv_glass rv_instances rv_lib rv_scale rv_coords rv_corrupt; do
    conv "$n" "$SCENES/review/$n/$n.blend" "$V02/$n" --no-preview
    if [[ -f "$V02/$n/report.json" ]]; then
        step "chk_$n" "grade:$GRADE/chk_$n.json" blender_clean -P "$SCRIPT_DIR/check_review_cases.py" -- --case "$n" --out-dir "$V02/$n" --grade "$GRADE/chk_$n.json" --log "$LOGS/conv_$n.log"
    else
        skip_step "chk_$n" "変換結果が無い"
    fi
done

# 異常系・手荒な使い方・プレビューの失敗(書けない出力先 / 元画像の保護 / 手直しされた PMX の退避 / 時間切れ ほか。Blender を何十回か動かす)
step robust_cli "grade:$GRADE/robust_cli.json" python3 -B "$SCRIPT_DIR/check_robust_cli.py" --blender "$BLENDER" --pkg "$PKG" --scenes "$SCENES" --rvscenes "$SCENES/review" --work "$WORK/robust" --grade "$GRADE/robust_cli.json" --poison "$POISON"

# big(100万頂点超): 既定(警告が出る) と --split auto
if [[ $QUICK -eq 0 && -f "$BG" ]]; then
    conv big "$BG" "$V02/big" --no-preview
    chk big big "$V02/big" "$BG" --options '{"split": false}'
    conv big_split "$BG" "$V02/big_split" --no-preview --split auto
    chk big_split big "$V02/big_split" "$BG" --options '{"split": true}'
else
    skip_step conv_big "--quick"
    skip_step conv_big_split "--quick"
fi

# ベイクが多く、オブジェクトも多いステージ(退行防止: ベイクが「シーンの大きさ」に引きずられない・時間切れでも壊れず1件にまとめて報告する)
if [[ $QUICK -eq 0 && -f "$SS" ]]; then
    conv stress "$SS" "$V02/stress" --no-preview
    if [[ -f "$V02/stress/report.json" ]]; then
        step chk_stress "grade:$GRADE/chk_stress.json" blender_clean -P "$SCRIPT_DIR/check_stress.py" -- --out-dir "$V02/stress" --blend "$SS" --manifest "$SCENES/stress/stress_bake.manifest.json" --grade "$GRADE/chk_stress.json" --max-sec 50
    else
        skip_step chk_stress "変換結果が無い"
    fi
    # 上限(秒)を小さくして時間切れの経路を通す
    export S2P_BAKE_BUDGET_SEC=8
    conv stress_budget "$SS" "$V02/stress_budget" --no-preview
    unset S2P_BAKE_BUDGET_SEC
    if [[ -f "$V02/stress_budget/report.json" ]]; then
        step chk_stress_budget "grade:$GRADE/chk_stress_budget.json" blender_clean -P "$SCRIPT_DIR/check_stress.py" -- --out-dir "$V02/stress_budget" --blend "$SS" --manifest "$SCENES/stress/stress_bake.manifest.json" --grade "$GRADE/chk_stress_budget.json" --budget
    else
        skip_step chk_stress_budget "変換結果が無い"
    fi
else
    skip_step conv_stress "--quick"
    skip_step conv_stress_budget "--quick"
fi

# --- 06 差分テスト(v0.1 と比べる) ------------------------------------------------------
if [[ -f "$V02/test_stage/report.json" && -n "$(ls $V01/test_stage/*.pmx 2>/dev/null)" ]]; then
    step diff_vs_v01 "grade:$GRADE/diff.json" blender_clean -P "$SCRIPT_DIR/diff_vs_v01.py" -- --v01-dir "$V01/test_stage" --v02-dir "$V02/test_stage" --grade "$GRADE/diff.json"
else
    skip_step diff_vs_v01 "v0.1 または v0.2 の結果が無い"
fi

# 差分テスト自身のテスト(実際の v0.2 出力を1箇所ずつ壊して、diff が検出するか)
if [[ -f "$V02/test_stage/report.json" && -n "$(ls $V01/test_stage/*.pmx 2>/dev/null)" ]]; then
    step selftest_diff "-" blender_clean -P "$SCRIPT_DIR/selftest_diff.py" -- "$V01/test_stage" "$V02/test_stage" "$WORK/selftest_diff"
else
    skip_step selftest_diff "v0.1 または v0.2 の結果が無い"
fi

# --- 07 UI 経路 -----------------------------------------------------------------------
step ui_operator "grade:$WORK/ui/ui_grade.json" blender_v02 -P "$SCRIPT_DIR/test_ui_operator_v2.py" -- "$WORK/ui" "$SCENES/test_stage"

# 画面付きのボタン操作(ウィンドウが開くので、--gui のときだけ)
if [[ $GUI -eq 1 ]]; then
    rm -rf "$WORK/gui"; mkdir -p "$WORK/gui"
    step ui_gui "-" "$BLENDER" --factory-startup --enable-event-simulate -P "$SCRIPT_DIR/test_ui_gui.py" -- "$WORK/gui" "$SCENES"
else
    skip_step ui_gui "画面が要るので省略(--gui で実行)"
fi

# --- 元の .blend が変わっていないか -----------------------------------------------------------
if shasum -a 256 -c "$WORK/scenes_sha_before.txt" > "$LOGS/blend_unchanged.log" 2>&1; then
    printf "%-34s ... OK   (変換に使った元の .blend は全て不変)\n" "[blend_unchanged]"
    printf "%s\t%s\t%s\t%s\n" "blend_unchanged" "0" "0" "-" >> "$STEPS_TSV"
else
    printf "%-34s ... NG   (元の .blend が変わっている: %s)\n" "[blend_unchanged]" "$LOGS/blend_unchanged.log"
    printf "%s\t%s\t%s\t%s\n" "blend_unchanged" "1" "0" "-" >> "$STEPS_TSV"
fi

# --- 08 一覧表 ------------------------------------------------------------------------
echo
python3 "$SCRIPT_DIR/summarize_tests_v2.py" --work "$WORK" --quick "$QUICK" --heavy "$HEAVY"
RC=$?
cleanup_pyc
exit $RC
