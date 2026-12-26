# -*- coding: utf-8 -*-
"""
cli.py
------
コマンドラインから（バックグラウンドの Blender で）変換・チェックするための入口。
アドオン画面の「PMXに変換」「チェックだけする」も、一時コピーに対してこれを別プロセスで動かしている。

使い方:
    blender -b <file.blend> --factory-startup --python-use-system-env --python-exit-code 1 -P <PKG>/cli.py -- [オプション]
    (環境変数 PYTHONPATH に <PKG> の親フォルダを入れておく。アドオンの画面・PMX変換.bat・PMX変換.command はこれを自動で行う)

    --out DIR            出力先（省略すると .blend の隣の「<名前>_PMX」フォルダ）
    --check-only         変換せず診断だけして report.json と 診断レポート.txt を書く
    --include-hidden     隠した/レンダー無効/ビューレイヤー除外のものも対象にする
    --no-bake            画像1枚で表せない材質のベイクをしない（単色にする）
    --bake-size N        ベイク画像の一辺のピクセル数（既定 1024。大きい物は下の目安で自動的に大きくなる）
    --bake-detail CM     大きいオブジェクトほどベイク画像を自動で大きくする目安（1px あたりの cm。既定 1.0、0 で自動調整なし。上限 4096px）
    --bake-lighting      実験的: Blender の光と影も模様にベイクする
    --no-part-bones      パーツごとのボーンを作らない
    --no-part-morphs     パーツごとの「非表示」モーフを作らない
    --part-group MODE    auto | object | collection（パーツのまとめ方。auto は 100 超でコレクション単位。1つずつ動かしたいときは object）
    --split MODE         none | auto（重いステージを複数 PMX に分ける。既定 none）
    --split-max N        --split auto のときの 1 ファイルの頂点数の上限（既定 300000）
    --scale S            PMX のスケール（既定 12.5）
    --no-preview         変換前後のプレビュー画像を作らない(既定は作る。失敗しても変換は成功のまま)
    --model-name NAME    PMX ファイル名・モデル名
    --flat-linear        単色の色を Blender の数値のまま書く（既定は sRGB(画面で見える値)に直して書く。MMD Tools と同じ素通しにしたいとき）
    --flat-srgb          （旧オプション。いまは既定なので何も変わりません）
    --source-blend PATH  元の .blend のパス（一時コピーを処理するときに、画像探索とレポート表示に使う）
    --run-id ID          画面から実行したときの識別子(report.json に入れる。古い結果との取り違え防止)
    --lang auto|en|ja    レポートやメッセージの言語(既定 auto = Blender の表示言語。別プロセスでは起動側が渡す)

終了コード: 0=成功、1=失敗。
結果は <出力先>/report.json（形式は report.py の先頭を参照）と 変換レポート.txt / 診断レポート.txt。

プレビュー画像: 変換後に preview.make_previews(context, out_dir, result, opts) を呼ぶ(別プロセスの Blender で描く。
時間切れ・描画できない環境でも変換は成功のまま、レポートに一言出すだけ)。
戻り値 {"before","after","compare","engine","view"} を report.json の previews に入れる(view = "camera:<カメラ名>" | "overview")。
"""

import argparse
import importlib
import os
import sys
import traceback

import bpy

_THIS = os.path.abspath(__file__)
_PKG_DIR = os.path.dirname(_THIS)

# 翻訳関数。パッケージを読むまでは英語のまま(_main で i18n.T に差し替える)
T = lambda s: s  # noqa: E731


def _import_package():
    """このファイルが入っているパッケージを、通常の import で読み込む。
    起動側(アドオンの画面・batch.py)が、パッケージの親フォルダを PYTHONPATH に入れて --python-use-system-env 付きで
    Blender を起動している前提(util.child_env)。sys.path や sys.modules は書き換えない。"""
    name = os.path.basename(_PKG_DIR)
    try:
        return importlib.import_module(name)
    except ImportError:
        print("[stage2pmx][ERROR] Cannot load the package '%s'. Run this script from the add-on panel or from PMX変換.bat / PMX変換.command. "  # noqa: i18n
              "To run it by hand, add '%s' to the PYTHONPATH environment variable and pass --python-use-system-env to Blender." % (name, os.path.dirname(_PKG_DIR)))
        raise SystemExit(2)


def parse_args(argv=None):
    if argv is None:
        argv = sys.argv
        argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser(prog="stage2pmx cli")
    p.add_argument("--out", default=None)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--include-hidden", action="store_true")
    p.add_argument("--no-bake", action="store_true")
    p.add_argument("--bake-size", type=int, default=1024)
    p.add_argument("--bake-detail", type=float, default=1.0)
    p.add_argument("--bake-lighting", action="store_true")
    p.add_argument("--no-part-bones", action="store_true")
    p.add_argument("--no-part-morphs", action="store_true")
    p.add_argument("--part-group", choices=["auto", "object", "collection"], default="auto")
    p.add_argument("--split", choices=["none", "auto"], default="none")
    p.add_argument("--split-max", type=int, default=300000)
    p.add_argument("--scale", type=float, default=12.5)
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--model-name", default=None)
    p.add_argument("--flat-srgb", action="store_true")      # 互換用(既定になった)
    p.add_argument("--flat-linear", action="store_true")
    p.add_argument("--source-blend", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--lang", choices=["auto", "en", "ja"], default="auto")
    return p.parse_args(argv)


def _default_out(blend_path):
    if blend_path:
        d = os.path.dirname(os.path.abspath(blend_path))
        stem = os.path.splitext(os.path.basename(blend_path))[0] or "Stage"
        return os.path.join(d, stem + "_PMX")
    return os.path.join(os.getcwd(), "Stage_PMX")


def main():
    try:
        return _main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        print("[stage2pmx][ERROR] " + T("Stopped by an unexpected error: %s") % exc)
        traceback.print_exc()
        return 1


def _main():
    global T
    pkg = _import_package()
    name = pkg.__name__
    build = importlib.import_module(name + ".build")
    report = importlib.import_module(name + ".report")
    _options = importlib.import_module(name + ".options")
    _util = importlib.import_module(name + ".util")
    Options, VERSION = _options.Options, _options.VERSION
    Notes, check_writable = _util.Notes, _util.check_writable
    i18n = importlib.import_module(name + ".i18n")
    T = i18n.T

    args = parse_args()
    i18n.set_language(args.lang)
    blend = args.source_blend or bpy.data.filepath or ""
    out_dir = os.path.abspath(args.out) if args.out else _default_out(blend)

    mode = "check" if args.check_only else "convert"

    # 出力先に書けるかを最初に確かめる(書けないときに、英語のトレースバックではなく日本語で止める)
    err = check_writable(out_dir)
    tex = os.path.join(out_dir, "textures")
    if err is None and mode == "convert":
        if os.path.exists(tex) and not os.path.isdir(tex):
            err = T("'textures' in the output folder is a file, not a folder: %s\n"
                    "Rename that file or choose a different output folder.") % tex
        elif os.path.isdir(tex):
            err = check_writable(tex)
    if err is not None:
        print("[stage2pmx][ERROR] " + err)
        return 1

    opts = Options(
        include_hidden=args.include_hidden,
        bake=not args.no_bake,
        bake_size=args.bake_size,
        bake_detail_cm=args.bake_detail,
        bake_lighting=args.bake_lighting,
        flat_srgb=not args.flat_linear,
        part_bones=not args.no_part_bones,
        part_morphs=not args.no_part_morphs,
        part_group=args.part_group,
        split=args.split,
        split_max_vertices=args.split_max,
        scale=args.scale,
        preview=not args.no_preview,
        model_name=args.model_name,
        source_blend=blend or None,
    ).normalized()

    notes = Notes(plan_mode=(mode == "check"))
    start_msg = T("stage2pmx v%s check started: %s") if mode == "check" else T("stage2pmx v%s conversion started: %s")
    notes.log(start_msg % (VERSION, blend or T("(untitled)")))

    # 前回の結果(どの PMX を前回の変換が書いたか)を読んでから、古いレポートを消す。
    # 古いレポートが残っていて成功と誤認されないよう、消す(画面側は run_id でも見分ける)
    previous = report.read_previous(out_dir)
    for stale in ("report.json",):
        p = os.path.join(out_dir, stale)
        if os.path.isfile(p):
            try:
                os.remove(p)
            except OSError:
                pass

    # 前回のプレビュー画像は今回の結果と食い違うので、先に消す(今回作れなかったときに古い画像が残らないように)
    if mode == "convert":
        try:
            preview = importlib.import_module(name + ".preview")
            preview.remove_previews(out_dir)
        except Exception:  # noqa: BLE001
            pass

    try:
        result = build.run(bpy.context, opts, out_dir, notes, mode=mode, blend_label=blend, previous=previous)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        result = {
            "version": VERSION, "ok": False, "mode": mode, "blend": blend, "out_dir": out_dir, "pmx_files": [],
            "elapsed_sec": 0.0,
            "counts": {"vertices": 0, "faces": 0, "materials": 0, "textures": 0, "bones": 0, "morphs": 0},
            "parts": [], "materials": [], "excluded": [], "textures": [],
            "auto_fixed": list(notes.auto_fixed), "warnings": list(notes.warnings),
            "manual": list(notes.manual) + [
                T("An unexpected error occurred during conversion: %s: %s\n  Please send the author 'conversion_log.txt' in the output folder (when run from the panel) and this report.") % (type(exc).__name__, exc)
            ],
            "readback": {"ok": False, "problems": []}, "previews": {"before": None, "after": None},
            "options": opts.to_dict(), "info": {}, "files": [],
            "written_files": dict((previous or {}).get("written_files") or {}),
            "written_textures": list((previous or {}).get("written_textures") or []),
        }
    if args.run_id:
        result["run_id"] = args.run_id

    # プレビュー(別プロセスで描く。失敗しても変換は成功のまま、レポートに一言出すだけ)
    if mode == "convert" and opts.preview and result.get("ok"):
        notes.progress(96, T("Creating preview images"))
        try:
            preview = importlib.import_module(name + ".preview")
            pv = preview.make_previews(bpy.context, out_dir, result, opts, log=notes.log)
            if isinstance(pv, dict):
                result["previews"] = {k: pv.get(k) for k in ("before", "after", "compare", "engine", "view") if pv.get(k) is not None}
                result["previews"].setdefault("before", None)
                result["previews"].setdefault("after", None)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            notes.warn(T("Could not create the preview images (the conversion result is not affected): %s") % exc)
            result["warnings"] = list(notes.warnings)

    try:
        txt_path, json_path = report.save(out_dir, result)
    except OSError as exc:
        print("[stage2pmx][ERROR] " + T("Could not write the report: %s") % exc)
        return 1
    notes.progress(100, T("Done"))
    notes.log(T("Report: %s") % txt_path)
    if mode == "convert":
        for p in result.get("pmx_files", []):
            notes.log("PMX: %s" % p)
    c = result["counts"]
    notes.log(T("RESULT ok=%s vertices=%d faces=%d materials=%d textures=%d bones=%d morphs=%d manual=%d check=%d %.1f s") % (
        result["ok"], c["vertices"], c["faces"], c["materials"], c["textures"], c["bones"], c["morphs"],
        len(result["manual"]), len(result["warnings"]), result["elapsed_sec"]))
    if mode == "check":
        return 0
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
