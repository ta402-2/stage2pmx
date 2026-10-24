# -*- coding: utf-8 -*-
"""
test_report_text.py  --  変換レポート.txt の組み立て(report.py)と、チェックだけの文面(util.Notes)の単体テスト

    blender -b --factory-startup -P tests/test_report_text.py -- [実際の report.json ...]

確かめること:
  1. 同じ種類のメッセージが多いとき、先頭 3 件だけ見せて「ほか N 件」に畳む(件数の取りこぼしが無い・順番が保たれる・
     少ないとき/種類が違うときは畳まない・report.json 側の元データは変えない)
  2. txt の並びが「手作業が必要なこと → 確認してほしいこと → (MMDでの使い方) → 自動で対応したこと」(利用者が動くものを先に出す)
  3. 「チェックだけ」のときは、手作業の文面が「書き出しています」ではなく「書き出されます」になる(まだ書き出していない)
  4. 実際の report.json(引数)から作った txt が、畳んだあとも「手作業」の全項目を含む
終了コード: 全部通れば 0、落ちれば 1。
"""

import copy
import importlib.util
import json
import os
import sys

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.environ.get("S2P_ADDON_DIR") or os.environ.get("S2P_PKG") or os.path.join(os.path.dirname(HERE), "stage2pmx")


def load_pkg():
    spec = importlib.util.spec_from_file_location("stage2pmx", os.path.join(PKG, "__init__.py"),
                                                  submodule_search_locations=[PKG])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["stage2pmx"] = mod
    spec.loader.exec_module(mod)
    return mod


RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print("  %s [%s] %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


def main():
    load_pkg()
    from stage2pmx import report
    from stage2pmx.util import Notes

    # --- 1. 畳み込み ---------------------------------------------------------------
    many = ["材質『P%d』は画像1枚で表せない構成(色を Color Attribute で作っています)のため焼き込みました" % i for i in range(8)]
    out = report.fold_repeated(list(many))
    check("fold.shows_3_and_summary", out[:3] == many[:3] and len(out) == 4 and "ほか 5 件" in out[3], str(out))
    few = many[:4]
    check("fold.few_not_folded", report.fold_repeated(list(few)) == few)
    mixed = [many[0], "『A』はカーブなので、メッシュにして取り込みました", many[1], "『B』はテキストなので、メッシュにして取り込みました"] + many[2:]
    out = report.fold_repeated(list(mixed))
    kept_orig = [m for m in out if not m.startswith("(")]
    check("fold.order_kept", [m for m in mixed if m in kept_orig] == kept_orig, str(out[:6]))
    check("fold.other_kinds_kept", "『A』はカーブなので、メッシュにして取り込みました" in out and "『B』はテキストなので、メッシュにして取り込みました" in out)
    n_shown = len([m for m in out if not m.startswith("(")])
    n_more = sum(int(m.split("ほか ")[1].split(" ")[0]) for m in out if m.startswith("("))
    check("fold.count_conserved", n_shown + n_more == len(mixed), "%d + %d != %d" % (n_shown, n_more, len(mixed)))
    check("fold.empty", report.fold_repeated([]) == [])
    # 数字だけ違うもの(インスタンス 3個 / 16個)は同じ種類として畳む
    inst = ["『S%d』のコレクションインスタンス %d個(元: X)を、実体化して取り込みました" % (i, i + 1) for i in range(6)]
    check("fold.digits_ignored", len(report.fold_repeated(list(inst))) == 4)
    src = list(many)
    report.fold_repeated(src)
    check("fold.input_unchanged", src == many)

    # --- 2./4. 並び順と、手作業の取りこぼしが無いこと ---------------------------------------
    base = {
        "version": "0.2.0", "ok": True, "mode": "convert", "blend": "/x/a.blend", "out_dir": "/x/a_PMX", "pmx_files": ["a.pmx"],
        "elapsed_sec": 1.0, "counts": {"vertices": 1, "faces": 1, "materials": 1, "textures": 0, "bones": 1, "morphs": 0},
        "parts": [], "materials": [], "excluded": [],
        "auto_fixed": list(many), "warnings": ["『W』には UV マップがありません。"],
        "manual": ["材質『M1』が使っている画像『a.png』が見つかりませんでした。\n  直すには: ①…", "材質『M2』の画像『b.png』を書き出せませんでした(x)。\n  直すには: ①…"],
        "readback": {"ok": True, "problems": []}, "previews": {"before": None, "after": None}, "options": {},
    }
    txt = report.build_text(copy.deepcopy(base))
    i_man, i_warn, i_fix = txt.index("手作業が必要なこと\n="), txt.index("確認してほしいこと\n="), txt.index("自動で対応したこと(読まなくてOK)\n=")
    check("order.manual_warn_fixed", i_man < i_warn < i_fix, "%d %d %d" % (i_man, i_warn, i_fix))
    check("order.all_manual_present", "『M1』" in txt and "『M2』" in txt)
    check("order.fold_in_txt", txt.count("『P") == 3 and "ほか 5 件" in txt)
    chk = copy.deepcopy(base)
    chk["mode"] = "check"
    txt2 = report.build_text(chk)
    check("order.check_mode_title", "変換すると自動で対応すること(読まなくてOK)" in txt2 and txt2.index("手作業が必要なこと\n=") < txt2.index("変換すると自動で対応すること(読まなくてOK)\n="))

    # --- 3. チェックだけの文面 ---------------------------------------------------------------
    msg = "材質『T18』が使っている画像『x』が見つかりませんでした。いまは単色(灰色)で書き出しています。\n  直すには: ①…"
    n_plan = Notes(quiet=True, plan_mode=True)
    n_plan.need_manual(msg)
    n_real = Notes(quiet=True, plan_mode=False)
    n_real.need_manual(msg)
    check("plan.future_tense", "書き出しています" not in n_plan.manual[0] and "変換すると単色(灰色)で書き出されます" in n_plan.manual[0], n_plan.manual[0])
    check("plan.convert_unchanged", n_real.manual[0] == msg)

    # --- 4'. 実際の report.json ----------------------------------------------------------------
    for path in sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []:
        if not os.path.isfile(path):
            continue
        r = json.load(open(path, encoding="utf-8"))
        t = report.build_text(copy.deepcopy(r))
        miss = [m.split("\n")[0] for m in r.get("manual", []) if m.split("\n")[0] not in t]
        check("real.%s.manual_all_in_txt" % os.path.basename(os.path.dirname(path)), not miss, str(miss[:2]))
        shown = sum(1 for m in r.get("auto_fixed", []) if m.split("\n")[0] in t)
        more = sum(int(line.split("ほか ")[1].split(" ")[0]) for line in t.splitlines() if "直前の行と同じ種類" in line)
        check("real.%s.autofixed_conserved" % os.path.basename(os.path.dirname(path)),
              shown + more == len(r.get("auto_fixed", [])),
              "表示 %d + 畳んだ %d != %d" % (shown, more, len(r.get("auto_fixed", []))))

    failed = [n for n, ok, _ in RESULTS if not ok]
    print("test_report_text: %d 件中 %d 件 失敗" % (len(RESULTS), len(failed)))
    return 1 if failed else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.exit(code)
