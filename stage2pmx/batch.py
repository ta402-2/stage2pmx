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


def _say(text=""):
    print(text, flush=True)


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
            summary.append((False, f, "ファイルが見つかりません"))
            n_ng += 1
            continue
        if not f.lower().endswith(".blend"):
            summary.append((False, f, ".blend ファイルではありません（.blend1 などのバックアップは変換できません。.blend を渡してください）"))
            n_ng += 1
            continue
        out = os.path.join(os.path.dirname(f), os.path.splitext(os.path.basename(f))[0] + "_PMX")
        _say(f"出力先: {out}")
        _say("変換中…（ステージによっては数分かかります）")
        cmd = [blender, "-b", f, "--factory-startup", "--python-exit-code", "1",
               "-P", cli, "--", "--out", out] + list(extra)
        try:
            rc = subprocess.call(cmd)
        except OSError as exc:
            rc = None
            _say(f"Blender を起動できませんでした: {exc}")
        if rc == 0 and os.path.isfile(os.path.join(out, "report.json")):
            summary.append((True, f, f"→ {out}"))
            n_ok += 1
        else:
            msg = f"変換に失敗しました（終了コード {rc}）。上のメッセージを確認してください。"
            if os.path.isfile(os.path.join(out, "変換レポート.txt")):
                msg += f"\n      理由は {os.path.join(out, '変換レポート.txt')} にも書いてあります。"
            summary.append((False, f, msg))
            n_ng += 1
    return summary, n_ok, n_ng


def main(argv):
    extra, files = _split_args(argv)
    if not files:
        _say("変換する .blend ファイルが指定されていません。")
        _say(".blend ファイルを、PMX変換.bat のアイコンにドラッグ＆ドロップしてください。")
        return 2
    cli = os.path.join(_script_dir(), "cli.py")
    if not os.path.isfile(cli):
        _say(f"cli.py が見つかりません: {cli}")
        _say("stage2pmx フォルダの中身がそろっているか確認してください。")
        return 1
    blender = _blender_exe()

    _say("============================================================")
    _say(" PMX変換（stage2pmx）")
    _say(f" Blender: {blender}")
    _say(f" ファイル数: {len(files)}")
    _say("============================================================")
    _say("※ 途中に英語の WARNING や ERROR が出ても、最後の「結果」が成功なら大丈夫です（Blender の内部ログです）。")

    summary, n_ok, n_ng = convert_files(files, extra, blender, cli)

    _say()
    _say("============================================================")
    _say(f" 結果: 成功 {n_ok} 件 / 失敗 {n_ng} 件")
    _say("============================================================")
    for ok, f, msg in summary:
        _say(f"{'OK' if ok else 'NG'}  {f}")
        _say(f"      {msg}")
    _say()
    if n_ok:
        _say("出力フォルダの「変換レポート.txt」を開いて、先頭の「手作業が必要なこと」を確認してください（0件なら、そのまま MMD で読み込めます）。")
    return 0 if n_ng == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
