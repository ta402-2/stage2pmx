# ドラッグ＆ドロップ版（PMX変換.bat）の本体
#
# .bat の中で「渡されたファイル名を1つずつ処理する」と、cmd がファイル名の
# 半角の ( ) , ; = を文法として解釈して壊れる。そこで .bat はファイル名を
# 解釈せずにここへ丸ごと渡し、1ファイルずつの変換と結果のまとめはここで行う。
#
# 使い方（Blender の中で動く）:
#   blender -b --factory-startup --python-exit-code 1 -P batch.py -- [cli.py へのオプション...] --files <.blend> ...
# 終了コード: 0 = 全部成功 / 1 = 失敗あり / 2 = ファイルの指定なし

import os
import subprocess
import sys


def _split_args(argv):
    args = argv[argv.index("--") + 1:] if "--" in argv else []
    if "--files" not in args:
        return args, []
    i = args.index("--files")
    return args[:i], [a for a in args[i + 1:] if a.strip()]


def _script_dir():
    try:
        return os.path.dirname(os.path.abspath(__file__))
    except NameError:  # -P で実行したときに __file__ が無い版への保険
        for i, a in enumerate(sys.argv):
            if a in ("-P", "--python") and i + 1 < len(sys.argv):
                return os.path.dirname(os.path.abspath(sys.argv[i + 1]))
        return os.getcwd()


# このファイルは単独で動く(パッケージを読まない)ので、言語の判定と小さな日本語辞書を自前で持つ。
# 文章は英語で書き、_t("...") で包む。OS の表示言語が日本語なら _JA で訳す(環境変数 S2P_LANG=en/ja で上書きできる)。
_JA = {
    "File not found": "ファイルが見つかりません",
    "Not a .blend file (backups such as .blend1 cannot be converted. Pass a .blend file)": ".blend ファイルではありません（.blend1 などのバックアップは変換できません。.blend を渡してください）",
    "Output: %s": "出力先: %s",
    "Converting... (some stages take several minutes)": "変換中…（ステージによっては数分かかります）",
    "Could not start Blender: %s": "Blender を起動できませんでした: %s",
    "Conversion failed (exit code %s). Check the messages above.": "変換に失敗しました（終了コード %s）。上のメッセージを確認してください。",
    "conversion_report.txt": "変換レポート.txt",
    "\n      The reason is also written in %s.": "\n      理由は %s にも書いてあります。",
    "No .blend file to convert was specified.": "変換する .blend ファイルが指定されていません。",
    "Drag and drop .blend files onto the %s icon.": ".blend ファイルを、%s のアイコンにドラッグ＆ドロップしてください。",
    "cli.py not found: %s": "cli.py が見つかりません: %s",
    "Check that the stage2pmx folder is complete.": "stage2pmx フォルダの中身がそろっているか確認してください。",
    " PMX conversion (stage2pmx)": " PMX変換（stage2pmx）",
    " Files: %d": " ファイル数: %d",
    "Note: WARNING or ERROR lines along the way are fine if the final 'Result' shows success (they are Blender's internal log).": "※ 途中に英語の WARNING や ERROR が出ても、最後の「結果」が成功なら大丈夫です（Blender の内部ログです）。",
    " Result: %d succeeded / %d failed": " 結果: 成功 %d 件 / 失敗 %d 件",
    "Open 'conversion_report.txt' in the output folder and check 'Needs manual work' at the top (if there are 0 items, you can load the model in MMD as is).": "出力フォルダの「変換レポート.txt」を開いて、先頭の「手作業が必要なこと」を確認してください（0件なら、そのまま MMD で読み込めます）。",
}
_LANG = "en"


def _os_lang():
    forced = os.environ.get("S2P_LANG", "").strip().lower()
    if forced in ("ja", "en"):
        return forced
    if os.name == "nt":
        try:
            import ctypes
            return "ja" if (ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF) == 0x11 else "en"
        except Exception:  # noqa: BLE001
            return "en"
    for k in ("LC_ALL", "LC_MESSAGES", "LANG"):
        v = os.environ.get(k, "")
        if v:
            return "ja" if v.lower().startswith("ja") else "en"
    return "en"


def _t(msg):
    return _JA.get(msg, msg) if _LANG == "ja" else msg


def _say(text=""):
    print(text, flush=True)


def _child_env(cli):
    """cli.py を動かす Blender に渡す環境変数(stage2pmx/util.py の child_env と同じ内容。このファイルは単独で動くので自前で持つ)。
    パッケージの親フォルダを PYTHONPATH に入れ(--python-use-system-env と組)、site-packages を読まず、__pycache__ を書かず、UTF-8 にする。"""
    env = os.environ.copy()
    parent = os.path.dirname(os.path.dirname(os.path.abspath(cli)))
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = parent + (os.pathsep + old if old else "")
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def _blender_exe():
    try:
        import bpy
        return bpy.app.binary_path
    except ImportError:
        return os.environ.get("BLENDER_EXE", "blender")


def convert_files(files, extra, blender, cli):
    summary = []
    n_ok = n_ng = 0
    for i, raw in enumerate(files, 1):
        f = os.path.abspath(raw.strip().strip('"'))
        _say()
        _say(f"---- [{i}/{len(files)}] {f}")
        if not os.path.isfile(f):
            summary.append((False, f, _t("File not found")))
            n_ng += 1
            continue
        if not f.lower().endswith(".blend"):
            summary.append((False, f, _t("Not a .blend file (backups such as .blend1 cannot be converted. Pass a .blend file)")))
            n_ng += 1
            continue
        out = os.path.join(os.path.dirname(f), os.path.splitext(os.path.basename(f))[0] + "_PMX")
        _say(_t("Output: %s") % out)
        _say(_t("Converting... (some stages take several minutes)"))
        cmd = [blender, "-b", f, "--factory-startup", "--python-use-system-env", "--python-exit-code", "1",
               "-P", cli, "--", "--out", out, "--lang", _LANG] + list(extra)
        try:
            rc = subprocess.call(cmd, env=_child_env(cli))
        except OSError as exc:
            rc = None
            _say(_t("Could not start Blender: %s") % exc)
        if rc == 0 and os.path.isfile(os.path.join(out, "report.json")):
            summary.append((True, f, f"→ {out}"))
            n_ok += 1
        else:
            msg = _t("Conversion failed (exit code %s). Check the messages above.") % rc
            report_txt = os.path.join(out, _t("conversion_report.txt"))
            if os.path.isfile(report_txt):
                msg += _t("\n      The reason is also written in %s.") % report_txt
            summary.append((False, f, msg))
            n_ng += 1
    return summary, n_ok, n_ng


def main(argv):
    global _LANG
    _LANG = _os_lang()
    extra, files = _split_args(argv)
    if not files:
        _say(_t("No .blend file to convert was specified."))
        _say(_t("Drag and drop .blend files onto the %s icon.") % "PMX変換.bat")  # noqa: i18n
        return 2
    cli = os.path.join(_script_dir(), "cli.py")
    if not os.path.isfile(cli):
        _say(_t("cli.py not found: %s") % cli)
        _say(_t("Check that the stage2pmx folder is complete."))
        return 1
    blender = _blender_exe()

    _say("============================================================")
    _say(_t(" PMX conversion (stage2pmx)"))
    _say(f" Blender: {blender}")
    _say(_t(" Files: %d") % len(files))
    _say("============================================================")
    _say(_t("Note: WARNING or ERROR lines along the way are fine if the final 'Result' shows success (they are Blender's internal log)."))

    summary, n_ok, n_ng = convert_files(files, extra, blender, cli)

    _say()
    _say("============================================================")
    _say(_t(" Result: %d succeeded / %d failed") % (n_ok, n_ng))
    _say("============================================================")
    for ok, f, msg in summary:
        _say(f"{'OK' if ok else 'NG'}  {f}")
        _say(f"      {msg}")
    _say()
    if n_ok:
        _say(_t("Open 'conversion_report.txt' in the output folder and check 'Needs manual work' at the top (if there are 0 items, you can load the model in MMD as is)."))
    return 0 if n_ng == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
