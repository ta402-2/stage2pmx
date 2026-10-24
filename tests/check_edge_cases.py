# -*- coding: utf-8 -*-
"""
check_edge_cases.py  --  変なシーン(何も無い・ライトだけ・全部隠れている・面が無い)を変換したとき、
                          落ちずに、日本語で説明が残るか

    python3 tests/check_edge_cases.py --name edge_empty --out <出力先> --log <変換のログ> --rc <終了コード> --grade <JSON>

判定:
  E01 Python の例外(Traceback / ReferenceError など)で落ちていない
  E02 report.json があり、読める(失敗でも「失敗した」と書いた report を残す)
  E03 ok=true なら PMX が実在して先頭が 'PMX '、ok=false なら warnings/manual に説明がある
  E04 何も出力するものが無いシーンでは、その旨が(日本語で)レポートに書かれている
  E05 edge_wire_only: 面を持たないメッシュは出力されず、小さい普通のメッシュ(TinyMat, 2三角形)だけが出る
標準の python3 だけで動く。終了コード 0/1。
"""
import argparse
import json
import os
import re
import sys

NOTHING = {"edge_empty", "edge_lights_only", "edge_hidden_only"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--rc", required=True)
    ap.add_argument("--grade", required=True)
    a = ap.parse_args()
    items = []

    def add(cid, ok, ok_msg, ng_msg, level="FAIL"):
        items.append({"id": f"{a.name}.{cid}", "status": "PASS" if ok else level, "message": ok_msg if ok else ng_msg})

    log = open(a.log, encoding="utf-8", errors="replace").read() if os.path.isfile(a.log) else ""
    bad = [w for w in ("Traceback (most recent call last)", "ReferenceError", "AttributeError", "KeyError", "IndexError", "TypeError", "ZeroDivisionError", "ValueError") if w in log]
    add("E01.no_exception", not bad, f"例外で落ちていない(終了コード {a.rc})", f"ログに Python の例外がある: {bad}  ← {a.log}")
    rp = os.path.join(a.out, "report.json")
    rep = None
    if os.path.isfile(rp):
        try:
            rep = json.load(open(rp, encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            add("E02.report", False, "", f"report.json を読めない: {exc}")
    else:
        add("E02.report", False, "", "report.json が無い(失敗した場合でも、失敗したと書いた report を残してほしい)")
    if rep is not None:
        add("E02.report", True, "report.json がある", "")
        text = "\n".join(rep.get("warnings", []) + rep.get("manual", []) + rep.get("auto_fixed", []))
        jp = bool(re.search(r"[぀-ヿ一-鿿]", text))
        if rep.get("ok"):
            pm = [os.path.join(a.out, f) if not os.path.isabs(f) else f for f in rep.get("pmx_files", [])]
            okp = bool(pm) and all(os.path.isfile(p) and open(p, "rb").read(4) == b"PMX " for p in pm)
            add("E03.ok_has_pmx", okp or a.name in NOTHING, f"ok=true で PMX が出ている({len(pm)}個)" if okp else "ok=true で、出力するものが無いので PMX は無し",
                "ok=true なのに PMX が無い/壊れている")
        else:
            add("E03.failed_explained", bool(text.strip()) and jp, "ok=false で、日本語の説明が warnings/manual にある", "ok=false なのに日本語の説明が warnings/manual に無い")
        if a.name in NOTHING:
            nothing_ok = (rep.get("ok") is False) or (not rep.get("materials") and not rep.get("parts"))
            add("E04.nothing_to_convert", nothing_ok, "出力するものが無いことを、失敗/空の結果として扱っている", "何も無いシーンなのに、材質やパーツが出ている")
            add("E04.explained", bool(text.strip()) and jp, "「変換できるものが無い」旨が日本語でレポートにある", "何も無いシーンなのに、レポートに日本語の説明が無い(利用者が原因を分からない)", level="WARN")
        if a.name == "edge_wire_only":
            tiny = [m for m in rep.get("materials", []) if m.get("source_material") == "TinyMat"]
            add("E05.tiny_only", rep.get("ok") and len(tiny) == 1 and tiny[0].get("face_count") == 2 and sum(m.get("face_count", 0) for m in rep.get("materials", [])) == 2,
                "面を持つ小さいメッシュだけが出力された(線・点だけのメッシュは出ていない)", f"出力が想定と違う: ok={rep.get('ok')} materials={[(m.get('source_material'), m.get('face_count')) for m in rep.get('materials', [])][:5]}")
    summ = {k: sum(1 for i in items if i["status"] == k) for k in ("PASS", "FAIL", "WARN")}
    json.dump({"suite": "check_edge_cases", "summary": summ, "items": items}, open(a.grade, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for i in items:
        if i["status"] != "PASS":
            print(f"  {i['status']} [{i['id']}] {i['message']}")
    print(f"[check_edge_cases] {a.name}: PASS={summ['PASS']} FAIL={summ['FAIL']} WARN={summ['WARN']}")
    return 1 if summ["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
