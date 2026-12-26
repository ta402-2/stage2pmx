# -*- coding: utf-8 -*-
"""
check_lang_en.py  --  英語モード(--lang en)の出力が英語になっているかの判定
    blender -b --factory-startup -P tests/check_lang_en.py -- --out-dir <--lang en で変換した出力> --grade <JSON>
確かめること:
  E01 英語名のファイルがある(conversion_report.txt / preview_before.png / preview_after.png / preview_compare.png)。日本語名のファイルは無い
  E02 conversion_report.txt に日本語の文字が無い(PMX の固定名 全ての親・パーツ・消_〇〇 は除く。テスト用ステージの名前は英数字が前提)
  E03 report.json の previews / 文章の一覧(auto_fixed / warnings / manual)に日本語が無い
終了コード: 0=OK, 1=NG
"""
import argparse
import json
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_testlib as TL  # noqa: E402

JP = re.compile(r"[ぁ-んァ-ン一-龥]")


def run(out_dir):
    R = TL.Results("check_lang_en")
    want = ["conversion_report.txt", "preview_before.png", "preview_after.png", "preview_compare.png"]
    missing = [f for f in want if not os.path.isfile(os.path.join(out_dir, f))]
    jp_files = [f for f in os.listdir(out_dir) if JP.search(f)] if os.path.isdir(out_dir) else []
    R.check("E01.english_file_names", not missing and not jp_files, "英語名のファイルがそろい、日本語名のファイルは無い",
            f"足りない英語名: {missing} / 残っている日本語名: {jp_files}")
    rep_path = os.path.join(out_dir, "conversion_report.txt")
    text = open(rep_path, encoding="utf-8-sig").read() if os.path.isfile(rep_path) else ""
    # PMX の中の固定名(全ての親・パーツ・消_〇〇)は MMD の画面に実際に出る名前なので、英語のレポートにも日本語のまま載る(除いて判定)
    def _strip_pmx_names(ln):
        return re.sub(r"全ての親|パーツ\d*|消_\S*", "", ln)
    jp_lines = [i + 1 for i, ln in enumerate(text.splitlines()) if JP.search(_strip_pmx_names(ln))]
    R.check("E02.report_english", bool(text) and not jp_lines, "conversion_report.txt は英語だけ",
            f"レポートに日本語の行がある({len(jp_lines)} 行): {jp_lines[:8]}" if text else "conversion_report.txt が無い")
    jp_json = []
    pj = os.path.join(out_dir, "report.json")
    if os.path.isfile(pj):
        rep = json.load(open(pj, encoding="utf-8"))
        for key in ("auto_fixed", "warnings", "manual"):
            for msg in rep.get(key) or []:
                if JP.search(str(msg)):
                    jp_json.append(f"{key}: {str(msg)[:50]}")
        for v in (rep.get("previews") or {}).values():
            if isinstance(v, str) and JP.search(v):
                jp_json.append(f"previews: {v}")
    R.check("E03.json_english", os.path.isfile(pj) and not jp_json, "report.json の文章に日本語が無い", f"report.json に日本語: {jp_json[:6]}")
    return R


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grade", default=None)
    a = ap.parse_args(argv)
    R = run(os.path.abspath(a.out_dir))
    R.print_report(show=("FAIL", "WARN", "PASS"))
    if a.grade:
        R.save(a.grade)
    s = R.summary()
    print("[check_lang_en] PASS=%d FAIL=%d WARN=%d" % (s["PASS"], s["FAIL"], s["WARN"]))
    return 1 if s["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
