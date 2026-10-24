# -*- coding: utf-8 -*-
"""
summarize_tests_v2.py  --  run_tests_v2.sh の最後に呼ばれる。結果の一覧表・速度/メモリの表を出して、終了コードを決める

    python3 tests/summarize_tests_v2.py --work <作業フォルダ> [--quick 0|1]

読むもの: <作業フォルダ>/steps.tsv(各ステップの 名前・終了コード・秒数・判定JSON)、grade/*.json、v02/*/report.json、logs/conv_*.time
書くもの: <作業フォルダ>/results_summary.txt / results_summary.json
終了コード: 1 つでも NG(判定の FAIL・ステップの失敗・速度の上限超え)があれば 1
標準の python3 だけで動く。
"""

import argparse
import json
import os
import re
import sys

# 速度の目安(秒)。変換1回の実時間(Blender の起動・読み込みを含む)。越えたら WARN / さらに越えたら NG。
# 参考: v0.1(MMD Tools 経由)は test_stage で約 15 秒、realistic(ライブ会場)で約 560 秒だった。
SPEED = {"test_stage": (20, 120), "realistic": (60, 300), "big": (60, 600), "big_split": (60, 600), "stress": (60, 240),
         "blind_shrine": (30, 120), "blind_live": (30, 120), "blind_room": (30, 120),
         "complex_theater": (30, 120), "complex_kitbash": (30, 120), "complex_festival": (90, 300)}
RSS_WARN_GB = 8.0


def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def grade_counts(path):
    d = load_json(path)
    if d is None:
        return None
    if "summary" in d:                      # 自作の Results 形式
        s = d["summary"]
        return {"PASS": s.get("PASS", 0), "FAIL": s.get("FAIL", 0), "WARN": s.get("WARN", 0), "INFO": s.get("INFO", 0), "SKIP": s.get("SKIP", 0), "_items": d.get("items", [])}
    if "passed" in d:                       # test_pmx_io.py の形式
        fails = [{"id": c.get("name"), "status": "FAIL", "message": str(c.get("detail", ""))[:200]} for c in d.get("cases", []) if c.get("status") == "fail"]
        return {"PASS": d.get("passed", 0), "FAIL": d.get("failed", 0), "WARN": 0, "INFO": 0, "SKIP": d.get("skipped", 0), "_items": fails}
    return None


def parse_time(path):
    """BSD /usr/bin/time -l の出力 -> (実時間秒, 最大メモリ MB)"""
    try:
        txt = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return None, None
    m = re.search(r"([\d.]+)\s+real", txt)
    r = re.search(r"(\d+)\s+maximum resident set size", txt)
    return (float(m.group(1)) if m else None), (int(r.group(1)) / (1024 * 1024) if r else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--quick", default="0")
    ap.add_argument("--heavy", default="0")
    a = ap.parse_args()
    work = a.work
    steps = []
    p = os.path.join(work, "steps.tsv")
    if os.path.isfile(p):
        for line in open(p, encoding="utf-8"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4:
                steps.append({"name": parts[0], "rc": parts[1], "sec": float(parts[2] or 0), "grade": parts[3]})
    out = []
    problems = []

    out.append("=" * 100)
    out.append(" 結果一覧")
    out.append("=" * 100)
    out.append(f" {'ステップ':<30} {'結果':<5} {'秒':>7}   {'PASS':>5} {'FAIL':>5} {'WARN':>5} {'INFO':>5}")
    out.append(" " + "-" * 78)
    fail_details = []
    totals = {"PASS": 0, "FAIL": 0, "WARN": 0, "SKIP": 0}
    no_oracle = os.environ.get("S2P_NO_ORACLE") == "1"      # MMD Tools のソースが無いまま回した(答え合わせ未実施)
    oracle_skipped = 0                                       # その結果 SKIP になった『MMD Tools と突き合わせる項目』の数
    for s in steps:
        res = "OK" if s["rc"] == "0" else ("SKIP" if s["rc"] == "SKIP" else "NG")
        g = None
        if s["grade"].startswith("grade:"):
            g = grade_counts(s["grade"][len("grade:"):])
        if g is not None:
            if g["FAIL"] > 0:
                res = "NG"
            row = f" {s['name']:<30} {res:<5} {s['sec']:>7.1f}   {g['PASS']:>5} {g['FAIL']:>5} {g['WARN']:>5} {g['INFO']:>5}"
            for k in ("PASS", "FAIL", "WARN", "SKIP"):
                totals[k] += g.get(k, 0)
            for it in g["_items"]:
                if it.get("status") == "FAIL":
                    fail_details.append((s["name"], it.get("id"), it.get("message", "")))
                if it.get("status") == "SKIP" and "S2P_NO_ORACLE" in (it.get("message") or ""):
                    oracle_skipped += 1
        else:
            row = f" {s['name']:<30} {res:<5} {s['sec']:>7.1f}"
        if res == "NG":
            problems.append(f"ステップ {s['name']} が NG")
        out.append(row)
    out.append(" " + "-" * 78)
    out.append(f" 判定項目の合計: PASS={totals['PASS']}  FAIL={totals['FAIL']}  WARN={totals['WARN']}")
    if no_oracle:
        skipped_steps = [x["name"] for x in steps if x["rc"] == "SKIP" and x["name"] in ("oracle_v01_test_stage", "diff_vs_v01", "selftest_diff")]
        out.append(f" !!! 答え合わせ未実施(S2P_NO_ORACLE=1): MMD Tools と突き合わせる項目 {oracle_skipped} 件以上と、v0.1 との差分テスト({', '.join(skipped_steps) or '-'})は SKIP。"
                   "これらは合格ではありません")

    # WARN の一覧(NG ではないが見ておくもの)
    warn_details = []
    gdir = os.path.join(work, "grade")
    for fn in sorted(os.listdir(gdir)) if os.path.isdir(gdir) else []:
        g = grade_counts(os.path.join(gdir, fn))
        if g:
            for it in g["_items"]:
                if it.get("status") == "WARN":
                    warn_details.append((fn[:-5], it.get("id"), it.get("message", "")))
    uig = grade_counts(os.path.join(work, "ui", "ui_grade.json"))
    if uig:
        for it in uig["_items"]:
            if it.get("status") == "WARN":
                warn_details.append(("ui", it.get("id"), it.get("message", "")))

    if fail_details:
        out.append("")
        out.append(" FAIL の詳細(最大 40 件)")
        for name, cid, msg in fail_details[:40]:
            out.append(f"   [{name}] {cid}: {msg[:230]}")
    if warn_details:
        out.append("")
        out.append(" WARN の詳細(NG ではないが確認したいもの。最大 30 件)")
        seen = set()
        n = 0
        for name, cid, msg in warn_details:
            key = (cid, msg[:80])
            if key in seen:
                continue
            seen.add(key)
            n += 1
            if n > 30:
                break
            out.append(f"   [{name}] {cid}: {msg[:230]}")

    # 速度・メモリ
    out.append("")
    out.append("=" * 100)
    out.append(" 速度とメモリ(変換1回。実時間は Blender の起動・読み込み込み)")
    out.append("=" * 100)
    out.append(f" {'シーン/設定':<22} {'実時間':>8} {'レポート秒':>9} {'頂点':>10} {'三角形':>10} {'材質':>6} {'最大メモリ':>10}   判定(目安: 警告/NG)")
    out.append(" " + "-" * 98)
    speed = {}
    for name, label in (("test_stage", "test_stage"), ("realistic", "realistic"), ("big", "big(100万頂点超)"), ("big_split", "big + --split auto"), ("stress", "stress(2000個・ベイク200)"), ("stress_budget", "stress + 時間上限8秒"),
                        ("opt_nobake", "test_stage --no-bake"), ("opt_hidden", "test_stage --include-hidden"),
                        ("blind_shrine", "初見: 神社(プレビュー込み)"), ("blind_live", "初見: ライブ会場(同)"), ("blind_room", "初見: 教室(同)"),
                        ("complex_theater", "複雑: 劇場(同)"), ("complex_kitbash", "複雑: 寄せ集め(同)"), ("complex_festival", "複雑: フェス会場(同)")):
        wall, rss = parse_time(os.path.join(work, "logs", f"conv_{name}.time"))
        rep = load_json(os.path.join(work, "v02", name, "report.json"))
        if wall is None and rep is None:
            continue
        el = rep.get("elapsed_sec") if rep else None
        counts = (rep or {}).get("counts", {})
        verdict = ""
        lim = SPEED.get(name)
        if lim and wall is not None:
            if wall > lim[1]:
                verdict = f"NG(> {lim[1]}s)"
                problems.append(f"速度: {label} の変換に {wall:.0f} 秒(上限 {lim[1]} 秒)")
            elif wall > lim[0]:
                verdict = f"WARN(> {lim[0]}s)"
            else:
                verdict = f"OK(< {lim[0]}s)"
        if rss is not None and rss / 1024 > RSS_WARN_GB:
            verdict += f" メモリ WARN(> {RSS_WARN_GB:.0f}GB)"
        speed[name] = {"wall_sec": wall, "report_sec": el, "max_rss_mb": rss, "counts": counts}
        out.append(f" {label:<22} {('%.1fs' % wall) if wall is not None else '-':>8} {('%.1fs' % el) if el is not None else '-':>9} {counts.get('vertices', '-'):>10} "
                   f"{counts.get('faces', '-'):>10} {counts.get('materials', '-'):>6} {('%.0fMB' % rss) if rss is not None else '-':>10}   {verdict}")
    v01 = [s for s in steps if s["name"] == "oracle_v01_test_stage" and s["rc"] == "0"]      # SKIP(MMD Tools なし)のときは比べない
    ts = speed.get("test_stage", {})
    if v01 and ts.get("wall_sec"):
        out.append(f" (参考)v0.1 で test_stage を変換: {v01[0]['sec']:.1f} 秒 → v0.2 は {ts['wall_sec']:.1f} 秒")

    out.append("")
    out.append("=" * 100)
    if problems:
        out.append(f" 総合: NG  ({len(problems)} 件)")
        for pr in problems:
            out.append(f"   - {pr}")
    else:
        out.append(" 総合: 全項目 OK" + ("(--quick: 重いステージは省略)" if a.quick == "1" else "")
                   + ("(複雑ステージのフェス会場は --heavy を付けたときだけ回す。今回は省略)" if a.heavy != "1" else "")
                   + ("  ※ただし MMD Tools の答え合わせは未実施(S2P_NO_ORACLE=1)" if no_oracle else ""))
    out.append("=" * 100)
    text = "\n".join(out)
    print(text)
    with open(os.path.join(work, "results_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(work, "results_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"ok": not problems, "problems": problems, "totals": totals, "no_oracle": no_oracle, "oracle_skipped_items": oracle_skipped, "speed": speed,
                   "steps": steps}, f, ensure_ascii=False, indent=2)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
