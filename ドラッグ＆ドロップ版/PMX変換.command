#!/bin/zsh
# =============================================================================
#  PMX変換.command  --  Blender のステージ(.blend)を PMX に変換します(Mac 用)
# =============================================================================
#  使い方
#    ・.blend ファイル(いくつでも)を、このファイルのアイコンにドラッグ＆ドロップする
#    ・または、このファイルをダブルクリック → 開いた黒い窓に .blend をドラッグして Enter
#  結果は、.blend と同じ場所の「<ファイル名>_PMX」フォルダに出ます。
#  元の .blend は書き換えません。MMD Tools は要りません。
#
#  ▼ Blender が自動で見つからないときだけ、下の設定行を書き換えてください。
#      例: BLENDER_SETTING="/Applications/Blender 4.2.app"
BLENDER_SETTING=""
#  ▼ 変換のオプション(上級者向け。はじめに読んでね.txt を参照)
#      例: EXTRA_OPTIONS="--include-hidden --split auto"
EXTRA_OPTIONS=""
# =============================================================================

emulate -L zsh
setopt NULL_GLOB

HERE="${0:A:h}"
CLI="$HERE/stage2pmx/cli.py"
# cli.py が通常の import でパッケージを読めるよう、パッケージの親($HERE)を PYTHONPATH に入れる(Blender には --python-use-system-env を付ける)。
# 利用者の site-packages は読まず、__pycache__ は書かず、文字コードは UTF-8 にする(本体の util.child_env と同じ)
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8 PYTHONUTF8=1
# レポートやメッセージの言語: 環境変数 S2P_LANG(en/ja)があればそれ。無ければ OS の言語(LANG など)が日本語なら ja、それ以外は en
S2P_UI_LANG="${S2P_LANG:-}"
if [[ -z "$S2P_UI_LANG" ]]; then
  case "${LC_ALL:-${LC_MESSAGES:-${LANG:-}}}" in
    ja*) S2P_UI_LANG=ja ;;
    *)   S2P_UI_LANG=en ;;
  esac
fi

# 結果が読めるうちに窓が閉じないようにする(ターミナルから直接実行したときだけ。入力が無い実行では待たない)
pause_end() {
  if [[ -t 0 && -t 1 && -z "$S2P_NO_PAUSE" ]]; then
    print -n -- "\nEnter キーを押すと終わります。"
    read -r _unused
  fi
}

die() {
  print -r -- ""
  print -r -- "$1"
  pause_end
  exit "${2:-2}"
}

# ---- 変換用パッケージの確認 ---------------------------------------------------
[[ -f "$CLI" ]] || die "stage2pmx フォルダが見つかりません: $HERE/stage2pmx
この PMX変換.command は、同じフォルダの中の stage2pmx フォルダを使います。フォルダごと置いたままにしてください。"

# ---- Blender を探す -----------------------------------------------------------
# 順番: 設定行 → 環境変数 BLENDER_EXE → /Applications/Blender.app → /Applications の新しい版 → Steam → PATH
find_blender() {
  setopt local_options numeric_glob_sort
  local c
  local -a cands
  if [[ -n "$BLENDER_SETTING" ]]; then
    if [[ -x "$BLENDER_SETTING" && -f "$BLENDER_SETTING" ]]; then BL="$BLENDER_SETTING"; return 0; fi
    if [[ -x "$BLENDER_SETTING/Contents/MacOS/Blender" ]]; then BL="$BLENDER_SETTING/Contents/MacOS/Blender"; return 0; fi
    BL_ERR="このファイルの設定行 BLENDER_SETTING の場所に Blender がありません: $BLENDER_SETTING"
    return 1
  fi
  if [[ -n "$BLENDER_EXE" ]]; then
    if [[ -x "$BLENDER_EXE" && -f "$BLENDER_EXE" ]]; then BL="$BLENDER_EXE"; return 0; fi
    if [[ -x "$BLENDER_EXE/Contents/MacOS/Blender" ]]; then BL="$BLENDER_EXE/Contents/MacOS/Blender"; return 0; fi
    BL_ERR="環境変数 BLENDER_EXE の場所に Blender がありません: $BLENDER_EXE"
    return 1
  fi
  cands=(
    /Applications/Blender.app/Contents/MacOS/Blender
    /Applications/Blender*.app/Contents/MacOS/Blender(On)
    "$HOME"/Applications/Blender.app/Contents/MacOS/Blender
    "$HOME"/Applications/Blender*.app/Contents/MacOS/Blender(On)
    "$HOME/Library/Application Support/Steam/steamapps/common/Blender/Blender.app/Contents/MacOS/Blender"
  )
  for c in "${cands[@]}"; do
    if [[ -x "$c" ]]; then BL="$c"; return 0; fi
  done
  c="$(command -v blender 2>/dev/null)"
  if [[ -n "$c" && -x "$c" ]]; then BL="$c"; return 0; fi
  BL_ERR="Blender が見つかりません。
  ・/Applications に Blender.app を入れてください(https://www.blender.org/download/ から。4.2 以降)
  ・すでに別の場所にあるときは、このファイルをテキストエディタで開き、先頭の BLENDER_SETTING の行に
    Blender の場所(例: /Applications/Blender 4.2.app)を書いてください"
  return 1
}

BL=""; BL_ERR=""
find_blender || die "$BL_ERR"

# ---- 変換する .blend を集める --------------------------------------------------
typeset -a files
files=("$@")
if (( ${#files} == 0 )); then
  if [[ -t 0 ]]; then
    print -r -- "変換したい .blend ファイルを、この窓にドラッグ＆ドロップして、Enter キーを押してください(複数OK)。"
    read -r line
    files=( ${(Q)${(z)line}} )
  fi
  if (( ${#files} == 0 )); then
    die "変換する .blend ファイルが指定されていません。
.blend ファイルを、この PMX変換.command のアイコンにドラッグ＆ドロップしてください。"
  fi
fi

print -r -- "============================================================"
print -r -- " PMX変換(stage2pmx)"
print -r -- " Blender: $BL"
print -r -- " ファイル数: ${#files}"
print -r -- "============================================================"
print -r -- "※ 途中に英語の WARNING や ERROR が出ても、最後の「結果」が成功なら大丈夫です(Blender の内部ログです)。"

typeset -a summary
n_ok=0; n_ng=0; i=0
for f in "${files[@]}"; do
  i=$((i + 1))
  f="${f:a}"
  print -r -- ""
  print -r -- "---- [$i/${#files}] $f"
  if [[ ! -f "$f" ]]; then
    summary+=("NG  $f"$'\n'"      ファイルが見つかりません")
    n_ng=$((n_ng + 1)); continue
  fi
  if [[ "${f:l}" != *.blend ]]; then
    summary+=("NG  $f"$'\n'"      .blend ファイルではありません(.blend1 などのバックアップは変換できません。.blend を渡してください)")
    n_ng=$((n_ng + 1)); continue
  fi
  out="${f:h}/${${f:t}:r}_PMX"
  print -r -- "出力先: $out"
  print -r -- "変換中…(ステージによっては数分かかります)"
  "$BL" -b "$f" --factory-startup --python-use-system-env --python-exit-code 1 -P "$CLI" -- --out "$out" --lang "$S2P_UI_LANG" ${=EXTRA_OPTIONS}
  rc=$?
  if (( rc == 0 )) && [[ -f "$out/report.json" ]]; then
    summary+=("OK  $f"$'\n'"      → $out")
    n_ok=$((n_ok + 1))
  else
    msg="      変換に失敗しました(終了コード $rc)。上のメッセージを確認してください。"
    for rp in "$out/変換レポート.txt" "$out/conversion_report.txt"; do
      [[ -f "$rp" ]] && msg+=$'\n'"      理由は $rp にも書いてあります。"
    done
    summary+=("NG  $f"$'\n'"$msg")
    n_ng=$((n_ng + 1))
  fi
done

print -r -- ""
print -r -- "============================================================"
print -r -- " 結果: 成功 $n_ok 件 / 失敗 $n_ng 件"
print -r -- "============================================================"
for s in "${summary[@]}"; do print -r -- "$s"; done
print -r -- ""
if (( n_ok > 0 )); then
  print -r -- "出力フォルダの「変換レポート.txt」(英語のときは conversion_report.txt)を開いて、先頭の「手作業が必要なこと」を確認してください(0件なら、そのまま MMD で読み込めます)。"
fi
pause_end
(( n_ng == 0 )) && exit 0
exit 1
