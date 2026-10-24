# -*- coding: utf-8 -*-
"""
check_rerun.py  --  同じ出力フォルダへ 2 回変換しても(「もう一度変換」を押しても)結果が変わらず、ゴミが増えないか

    python3 tests/check_rerun.py --first <1回目の出力のコピー> --second <同じフォルダへ2回目に出力した結果> [--fresh <別の新しいフォルダへの結果>] --grade <JSON>

判定:
  K01 ファイル一覧が同じ(2回目で `_1` 付きの重複画像や古いファイルが増えていない)
  K02 PMX がバイト単位で同じ(再現性。違えば WARN)
  K03 report.json が(所要時間・日時を除いて)同じ
  K04 新しいフォルダに出した結果とも PMX が同じ(再現性)
標準の python3 だけで動く。終了コード 0/1。
"""
import argparse
import hashlib
import json
import os
import sys


def listing(d):
    out = {}
    for dp, dn, fn in os.walk(d):
        for f in fn:
            p = os.path.join(dp, f)
            out[os.path.relpath(p, d)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def strip_report(d):
    r = json.load(open(os.path.join(d, "report.json"), encoding="utf-8"))
    for k in ("elapsed_sec", "out_dir", "pmx_files", "previews", "blend"):
        r.pop(k, None)
    for k in list(r.keys()):
        if k in ("time", "timestamp", "date"):
            r.pop(k)
    return json.dumps(r, ensure_ascii=False, sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", required=True)
    ap.add_argument("--second", required=True)
    ap.add_argument("--fresh", default=None)
    ap.add_argument("--grade", required=True)
    a = ap.parse_args()
    items = []

    def add(cid, ok, ok_msg, ng_msg, level="FAIL"):
        items.append({"id": cid, "status": "PASS" if ok else level, "message": ok_msg if ok else ng_msg})

    l1, l2 = listing(a.first), listing(a.second)
    extra = sorted(set(l2) - set(l1))
    gone = sorted(set(l1) - set(l2))
    add("K01.same_files", not extra and not gone, f"2回目でもファイル一覧が同じ({len(l1)}個)", f"ファイル一覧が変わった: 増えた={extra[:5]} 消えた={gone[:5]}")
    pm1 = {k: v for k, v in l1.items() if k.lower().endswith(".pmx")}
    pm2 = {k: v for k, v in l2.items() if k.lower().endswith(".pmx")}
    add("K02.pmx_identical", pm1 == pm2 and bool(pm1), "2回目の PMX は1回目とバイト単位で同じ", "2回目の PMX が1回目と違う(再現性が無い)", level="WARN")
    tex1 = {k: v for k, v in l1.items() if k.startswith("textures")}
    tex2 = {k: v for k, v in l2.items() if k.startswith("textures")}
    add("K02.textures_identical", tex1 == tex2, "テクスチャも同じ", f"テクスチャが違う: {sorted(set(tex1.items()) ^ set(tex2.items()))[:3]}", level="WARN")
    try:
        add("K03.report_same", strip_report(a.first) == strip_report(a.second), "report.json は(所要時間などを除いて)同じ", "report.json の内容が2回目で変わった", level="WARN")
    except Exception as exc:  # noqa: BLE001
        add("K03.report_same", False, "", f"report.json を比べられない: {exc}")
    if a.fresh:
        l3 = listing(a.fresh)
        pm3 = {k: v for k, v in l3.items() if k.lower().endswith(".pmx")}
        add("K04.fresh_identical", pm1 == pm3, "新しいフォルダに出しても PMX が同じ", "新しいフォルダに出すと PMX が違う(出力先に依存している)", level="WARN")
    summ = {k: sum(1 for i in items if i["status"] == k) for k in ("PASS", "FAIL", "WARN")}
    json.dump({"suite": "check_rerun", "summary": summ, "items": items}, open(a.grade, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for i in items:
        if i["status"] != "PASS":
            print(f"  {i['status']} [{i['id']}] {i['message']}")
    print(f"[check_rerun] PASS={summ['PASS']} FAIL={summ['FAIL']} WARN={summ['WARN']}")
    return 1 if summ["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
