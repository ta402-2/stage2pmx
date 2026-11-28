@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem This file is Shift_JIS (CP932) + CRLF. Lines up to "chcp 932" and after "chcp 65001" must be ASCII only.
for /f "tokens=2 delims=:" %%a in ('chcp') do set "S2P_OLDCP=%%a"
chcp 932 >nul 2>&1
rem ============================================================================
rem  PMX変換.bat  --  Blender のステージ(.blend)を PMX に変換します(Windows 用)
rem ============================================================================
rem  使い方
rem    .blend ファイル(いくつでも)を、このファイルのアイコンにドラッグ＆ドロップするだけです。
rem    結果は、.blend と同じ場所の「ファイル名_PMX」フォルダに出ます。
rem    元の .blend は書き換えません。MMD Tools は要りません。
rem
rem  Blender が自動で見つからないときだけ、下の設定行を書き換えてください。
rem  Blender は次の順で探します。
rem    1. 下の設定行  2. 環境変数 BLENDER_EXE  3. Program Files の Blender Foundation の下(一番新しい版)
rem    4. Steam の標準の場所  5. PATH
rem  (3 は、フォルダ名の並び順で一番後ろのものを使います。例えば Blender 4.2 と Blender 5.0 なら 5.0)
rem  設定の例(set の行の = のあとに、blender.exe があるフォルダか blender.exe そのものを書く)
rem    set "BLENDER_SETTING=C:\Program Files\Blender Foundation\Blender 4.2"
rem  このファイルは Shift_JIS(メモ帳の表示では ANSI)で保存してあります。メモ帳で書き換えたら、
rem  文字コードは変えずに(ANSI のまま)上書き保存してください。UTF-8 で保存すると動かなくなります。
set "BLENDER_SETTING="
rem
rem  変換のオプション(上級者向け。はじめに読んでね.txt を参照)
rem    例  set "EXTRA_OPTIONS=--include-hidden --split auto"
set "EXTRA_OPTIONS="
rem ============================================================================
rem  文字コードについて(作る人向け)
rem    日本語版 Windows の cmd は、UTF-8 で保存した .bat を chcp 65001 で読ませると、日本語を含む行の
rem    長さを数え違えて、行の途中を命令として実行してしまう。そのため、このファイルは Shift_JIS で保存し、
rem    上の chcp 932 で日本語の行を正しく読ませる。Blender を動かす直前に chcp 65001 にして、Blender の
rem    出力の日本語(ファイルの場所など)が化けないようにする。切り替えた後の行は英数字(ASCII)だけで書く。
rem    文字コードを切り替えると窓の表示が消えるので、切り替えるのは何も表示していないときだけにする。
rem ============================================================================
set "S2P_RC=0"
set "BL="
set "BATCH=%~dp0stage2pmx\batch.py"

rem ---- 引数(ドロップされたファイル)の確認 ------------------------------------
rem  ファイル名は cmd に解釈させず、そのまま batch.py に渡す(半角の括弧などで壊れないように)。
rem  そのため、ファイル名の一覧は、このファイルの中で1回だけ、ブロックの外で使う。
if "%~1"=="" (
  echo.
  echo .blend ファイルを、この PMX変換.bat のアイコンにドラッグ＆ドロップしてください。
  echo ダブルクリックだけでは動きません。複数のファイルを一度にドロップしても構いません。
  set "S2P_RC=2"
)

rem ---- 変換用パッケージの確認 --------------------------------------------------
if "%S2P_RC%"=="0" if not exist "%BATCH%" (
  echo.
  echo stage2pmx フォルダが見つかりません: "%~dp0stage2pmx"
  echo この PMX変換.bat は、同じフォルダの中の stage2pmx フォルダを使います。フォルダごと置いたままにしてください。
  set "S2P_RC=2"
)

rem ---- Blender を探す -----------------------------------------------------------
if "%S2P_RC%"=="0" if defined BLENDER_SETTING if exist "%BLENDER_SETTING%\blender.exe" set "BL=%BLENDER_SETTING%\blender.exe"
if "%S2P_RC%"=="0" if defined BLENDER_SETTING if not defined BL if exist "%BLENDER_SETTING%" set "BL=%BLENDER_SETTING%"
if "%S2P_RC%"=="0" if defined BLENDER_SETTING if not defined BL (
  echo.
  echo このファイルの設定行 BLENDER_SETTING の場所に Blender が見つかりません: "%BLENDER_SETTING%"
  echo 場所を確かめて書き直すか、設定行を空にしてください。
  set "S2P_RC=2"
)
if "%S2P_RC%"=="0" if not defined BL if defined BLENDER_EXE if exist "%BLENDER_EXE%" set "BL=%BLENDER_EXE%"
if "%S2P_RC%"=="0" if not defined BL for /f "delims=" %%D in ('dir /b /ad /o:n "%ProgramFiles%\Blender Foundation\Blender *" 2^>nul') do if exist "%ProgramFiles%\Blender Foundation\%%D\blender.exe" set "BL=%ProgramFiles%\Blender Foundation\%%D\blender.exe"
if "%S2P_RC%"=="0" if not defined BL if exist "%ProgramFiles(x86)%\Steam\steamapps\common\Blender\blender.exe" set "BL=%ProgramFiles(x86)%\Steam\steamapps\common\Blender\blender.exe"
if "%S2P_RC%"=="0" if not defined BL for /f "delims=" %%P in ('where blender.exe 2^>nul') do if not defined BL set "BL=%%P"
if "%S2P_RC%"=="0" if not defined BL (
  echo.
  echo Blender が見つかりません。
  echo   ・Blender を入れてください。https://www.blender.org/download/ から。4.2 以降。
  echo   ・すでに別の場所に入れているときは、この PMX変換.bat をメモ帳で開き、
  echo     先頭近くの BLENDER_SETTING の行に Blender の場所を書いてください。
  set "S2P_RC=2"
)

rem ---- 変換(1ファイルずつの処理と結果のまとめは batch.py が行う) ---------------
rem  ここで文字コードを UTF-8(65001)に切り替える。この行より下は英数字(ASCII)だけで書くこと。
if "%S2P_RC%"=="0" chcp 65001 >nul
if "%S2P_RC%"=="0" "%BL%" -b --factory-startup --python-exit-code 1 -P "%BATCH%" -- %EXTRA_OPTIONS% --files %*
if "%S2P_RC%"=="0" if errorlevel 1 set "S2P_RC=1"
if "%S2P_RC%"=="0" if not errorlevel 0 set "S2P_RC=1"

echo.
pause
if defined S2P_OLDCP chcp %S2P_OLDCP% >nul 2>&1
exit /b %S2P_RC%
