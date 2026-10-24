# -*- coding: utf-8 -*-
"""
check_check_only.py  --  「チェックだけする」(--check-only)の結果が、本当の変換の予告になっているか・読み取り専用か

    python3 tests/check_check_only.py --check-dir <check-onlyの出力> --convert-dir <同じ.blendの本変換の出力> \
        --blend <元の.blend> --sha-before <変換前のSHA256> --grade <結果JSON>

判定:
  C01 mode が check / ok / PMX が出来ていない / 診断レポート.txt がある
  C02 counts(頂点・面・材質・ボーン・モーフ)が本変換と一致(予告として使える)
  C03 excluded の集合が本変換と一致
  C04 材質の (元の材質, 種類, ベイク, 透明の種類) の集合が本変換と一致
  C05 元の .blend が変わっていない(SHA256)
標準の python3 だけで動く(Blender 不要)。終了コード 0/1。
"""
import argparse
import hashlib
import json
import os
import sys




class R:
    def __init__(self):
        self.items = []

    def add(self, cid, ok, msg_ok, msg_ng, level="FAIL"):
        self.items.append({"id": cid, "status": "PASS" if ok else level, "message": msg_ok if ok else msg_ng})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-dir", required=True)
    ap.add_argument("--convert-dir", required=True)
    ap.add_argument("--blend", required=True)
    ap.add_argument("--sha-before", required=True)
    ap.add_argument("--grade", required=True)
    a = ap.parse_args()
    r = R()
    cp = os.path.join(a.check_dir, "report.json")
    vp = os.path.join(a.convert_dir, "report.json")
    if not (os.path.isfile(cp) and os.path.isfile(vp)):
        r.add("C01.reports", False, "", f"report.json が無い: {cp} / {vp}")
    else:
        c = json.load(open(cp, encoding="utf-8"))
        v = json.load(open(vp, encoding="utf-8"))
        pmx = [f for f in os.listdir(a.check_dir) if f.lower().endswith(".pmx")]
        r.add("C01.mode", c.get("mode") == "check" and c.get("ok") is True and not pmx and not c.get("pmx_files"),
              "mode=check, ok=true, PMX は作っていない", f"mode={c.get('mode')} ok={c.get('ok')} PMX={pmx} pmx_files={c.get('pmx_files')}")
        r.add("C01.diag_txt", os.path.isfile(os.path.join(a.check_dir, "診断レポート.txt")), "診断レポート.txt がある", "診断レポート.txt が無い")
        diffs = [f"{k}: check={c.get('counts', {}).get(k)} / convert={v.get('counts', {}).get(k)}" for k in ("vertices", "faces", "materials", "bones", "morphs")
                 if c.get("counts", {}).get(k) != v.get("counts", {}).get(k)]
        r.add("C02.counts", not diffs, "予告の頂点・面・材質・ボーン・モーフの数が本変換と一致", "予告が本変換と違う: " + "; ".join(diffs))
        ce = sorted((e["object"], e["reason"]) for e in c.get("excluded", []))
        ve = sorted((e["object"], e["reason"]) for e in v.get("excluded", []))
        r.add("C03.excluded", ce == ve, f"excluded が本変換と一致({len(ve)}件)", f"excluded が違う: check={ce[:4]} / convert={ve[:4]}")
        key = lambda m: (m.get("source_material"), m.get("kind"), bool(m.get("baked")), m.get("alpha_mode"))  # noqa: E731
        cm = sorted(map(str, (key(m) for m in c.get("materials", []))))
        vm = sorted(map(str, (key(m) for m in v.get("materials", []))))
        r.add("C04.materials", cm == vm, f"材質の種類・ベイク・透明の判定が本変換と一致({len(vm)}件)", f"材質の判定が違う: 差 {sorted(set(cm) ^ set(vm))[:4]}", level="WARN")
    h = hashlib.sha256(open(a.blend, "rb").read()).hexdigest()
    r.add("C05.blend_unchanged", h == a.sha_before, "元の .blend は変わっていない", "チェックだけで元の .blend が変わった")
    summ = {k: sum(1 for i in r.items if i["status"] == k) for k in ("PASS", "FAIL", "WARN")}
    json.dump({"suite": "check_check_only", "summary": summ, "items": r.items}, open(a.grade, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    for i in r.items:
        if i["status"] != "PASS":
            print(f"  {i['status']} [{i['id']}] {i['message']}")
    print(f"[check_check_only] PASS={summ['PASS']} FAIL={summ['FAIL']} WARN={summ['WARN']}")
    return 1 if summ["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
