# -*- coding: utf-8 -*-
"""
cli.py
------
バックグラウンドBlenderから呼び出すエントリポイント。

使い方:
    blender -b stage.blend -P <PKG>/cli.py -- --out DIR [--check-only]
        [--include-hidden] [--no-bake] [--bake-size 1024] [--scale 12.5] [--part-bones]

stage2pmx がアドオンとしてインストールされていなくても動くように、
自分がどこに置かれていても "stage2pmx" パッケージを import できるよう sys.path を細工する。
"""

import argparse
import os
import sys
import traceback

import bpy

_THIS_FILE = os.path.abspath(__file__)
_PKG_DIR = os.path.dirname(_THIS_FILE)          # .../stage2pmx
_PKG_PARENT = os.path.dirname(_PKG_DIR)          # stage2pmx を import できるようにする親ディレクトリ

if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

# 既に "stage2pmx" という名前で(インストール済みアドオンとして)読み込まれていなければ、
# このファイル自身が入っているディレクトリ構成から読み込む。
if "stage2pmx" in sys.modules:
    s2p = sys.modules["stage2pmx"]
else:
    import importlib
    s2p = importlib.import_module(os.path.basename(_PKG_DIR))
    sys.modules.setdefault("stage2pmx", s2p)


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    p = argparse.ArgumentParser(prog="stage2pmx cli")
    p.add_argument("--out", required=True)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--include-hidden", action="store_true")
    p.add_argument("--no-bake", action="store_true")
    p.add_argument("--bake-size", type=int, default=1024)
    p.add_argument("--scale", type=float, default=12.5)
    p.add_argument("--part-bones", action="store_true")
    p.add_argument(
        "--model-name",
        default=None,
        help=(
            "PMXファイル名・MMDモデル名(内部名)に使う名前。省略時は開いている.blendの"
            "ファイル名から自動的に決める(UIの「PMXに変換」はコピー上で処理するため、"
            "このオプションで元のファイル名を明示的に渡す)"
        ),
    )
    return p.parse_args(argv)


def get_model_name():
    path = bpy.data.filepath
    if not path:
        return "Stage"
    base = os.path.basename(path)
    name, _ext = os.path.splitext(base)
    return name or "Stage"


def main():
    """エントリポイント。例外を外へ漏らさない(漏らすと、呼び出し元の
    subprocess.run() が returncode==0 のまま終了してしまい、実際には失敗して
    いるのに「成功」と誤判定される)。必ずここで捕まえ、日本語メッセージを出して
    sys.exit(1) する。"""
    try:
        return _main_impl()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        print("[stage2pmx][ERROR] 変換中に予期しないエラーが発生し、処理を中断しました。")
        print(f"[stage2pmx][ERROR] {exc}")
        traceback.print_exc()
        return 1


def _main_impl():
    args = parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    options = {
        "include_hidden": args.include_hidden,
        "bake_textures": not args.no_bake,
        "bake_size": args.bake_size,
        "part_bones": args.part_bones,
        "scale": args.scale,
    }

    context = bpy.context
    model_name = args.model_name if args.model_name else get_model_name()

    if args.check_only:
        diag = s2p.analyze.diagnose_scene(context, include_hidden=options["include_hidden"])
        txt_path, json_path = s2p.report.save_check_report(out_dir, diag, options)
        print(f"[stage2pmx] 診断レポート: {txt_path}")
        print(f"[stage2pmx] 対象オブジェクト数: {len(diag['classification']['targets'])}")
        return 0

    warnings = []
    dev_path = os.environ.get("S2P_MMD_TOOLS_PATH")
    mod_name = s2p.mmd_bridge.ensure_mmd_tools(dev_path=dev_path, warnings=warnings)
    for w in warnings:
        print(f"[stage2pmx][WARN] {w}")
    if mod_name is None or not s2p.mmd_bridge.is_available():
        print("[stage2pmx][ERROR] MMD Tools を有効化できなかったため、PMXを書き出せません。")
        return 1

    result = s2p.convert.run(context, options, out_dir, model_name)
    txt_path, json_path = s2p.report.save_convert_report(out_dir, result, model_name)

    print(f"[stage2pmx] PMX: {result['pmx_path']}")
    print(f"[stage2pmx] 変換レポート: {txt_path}")
    print(f"[stage2pmx] 頂点数: {result['vertex_count']} / 材質数: {result['material_count']}")
    if result["unfixable"]:
        print(f"[stage2pmx] 手動対応が必要な項目: {len(result['unfixable'])}件(レポート参照)")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
