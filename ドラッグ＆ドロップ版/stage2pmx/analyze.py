# -*- coding: utf-8 -*-
"""
analyze.py
----------
「チェックだけする」用の診断。.blend の中身は一切変更しない（変換も書き出しもしない）。

v0.1 は専用の簡易診断だったが、v0.2 は変換と全く同じ処理（collect → materials → parts → build）を
「書き出さない・ベイクしない・画像をコピーしない」モードで動かす。だから、チェックで出る頂点数・材質数・
パーツ・「直せる/直せない」は、実際の変換結果と食い違わない。
結果は変換と同じ形（report.json の mode="check"）。
"""

from . import build


def diagnose(context, opts, notes, out_dir, blend_label=""):
    """読み取り専用の診断。戻り値は build.run(mode="check") の dict。"""
    return build.run(context, opts, out_dir, notes, mode="check", blend_label=blend_label)


def summarize(result, limit=12):
    """画面のポップアップ用に、診断結果を短い行のリストにする。"""
    c = result["counts"]
    lines = [
        "変換すると: 頂点 %d / 面 %d / 材質 %d / パーツ %d / ボーン %d / モーフ %d" % (
            c["vertices"], c["faces"], c["materials"], len(result["parts"]), c["bones"], c["morphs"]),
    ]
    for key, label in (("manual", "手作業が必要"), ("warnings", "確認してほしい")):
        items = result.get(key) or []
        if items:
            lines.append("%s: %d件" % (label, len(items)))
            lines.extend("  ・" + s.split("\n")[0][:100] for s in items[:limit])
    return lines
