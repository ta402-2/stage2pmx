# -*- coding: utf-8 -*-
"""
check_bake_detail.py  --  大きいオブジェクトほどベイク画像が自動で大きくなるか(--bake-detail)の判定
    blender -b --factory-startup -P tests/check_bake_detail.py -- --out-dir <既定で変換した出力> --out-dir0 <--bake-detail 0 で変換した出力> --grade <JSON>
確かめること(シーンは make_bake_detail_stage.py):
  BD01 3つのオブジェクトの材質が全部ベイクされ、画像が実在する
  BD02 既定(1px ≈ 1cm): BigFloor(40m)=4096px / LongWall(20m)=2048px / SmallBox(1m)=1024px(設定値のまま)
  BD03 --bake-detail 0: 3つとも 1024px(自動調整なし)
  BD04 変換レポート.txt(既定)に「自動で大きくしました」の知らせがあり、--bake-detail 0 では無い
  BD05 PNG の縦横が同じ(正方形)
終了コード: 0=OK, 1=NG
"""
import argparse
import json
import os
import struct
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_testlib as TL  # noqa: E402

EXPECT = {"BigFloor": 4096, "LongWall": 2048, "SmallBox": 1024}


def png_size(path):
    with open(path, "rb") as f:
        h = f.read(24)
    if h[:8] != b"\x89PNG\r\n\x1a\n" or h[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", h[16:24])


def baked_sizes(out_dir):
    """{オブジェクト名: (w, h)}。report.json の materials から、ベイクした材質の画像を拾う。"""
    rep = json.load(open(os.path.join(out_dir, "report.json"), encoding="utf-8"))
    sizes = {}
    for m in rep.get("materials", []):
        if not m.get("baked") or not m.get("texture"):
            continue
        parts = m.get("parts") or []
        p = os.path.join(out_dir, m["texture"].replace("\\", "/"))
        if os.path.isfile(p):
            sizes[parts[0] if parts else m.get("name")] = png_size(p)
    return sizes


def run(out_dir, out_dir0):
    R = TL.Results("check_bake_detail")
    s1 = baked_sizes(out_dir) if os.path.isfile(os.path.join(out_dir, "report.json")) else {}
    s0 = baked_sizes(out_dir0) if os.path.isfile(os.path.join(out_dir0, "report.json")) else {}
    missing = [k for k in EXPECT if k not in s1 or s1[k] is None]
    R.check("BD01.baked_images", not missing, "3つのオブジェクトの材質がベイクされ、画像がある", f"ベイク画像が無い: {missing} (あるもの: {sorted(s1)})")
    bad = {k: s1.get(k) for k in EXPECT if s1.get(k) and s1[k][0] != EXPECT[k]}
    R.check("BD02.auto_size", not missing and not bad, "既定: BigFloor 4096 / LongWall 2048 / SmallBox 1024 px",
            f"自動サイズが想定外(想定 {EXPECT}): {bad}")
    bad0 = {k: s0.get(k) for k in EXPECT if not s0.get(k) or s0[k][0] != 1024}
    R.check("BD03.detail_off", not bad0, "--bake-detail 0: 3つとも 1024 px", f"--bake-detail 0 なのに 1024 でない: {bad0}")
    def report_text(d):
        p = os.path.join(d, "変換レポート.txt")
        return open(p, encoding="utf-8-sig").read() if os.path.isfile(p) else ""
    t1, t0 = report_text(out_dir), report_text(out_dir0)
    R.check("BD04.report_note", ("ベイク画像を自動で大きくしました" in t1) and ("ベイク画像を自動で大きくしました" not in t0),
            "レポート: 既定では『自動で大きくしました』の知らせがあり、--bake-detail 0 では無い",
            f"レポートの知らせが想定外(既定にある={('ベイク画像を自動で大きくしました' in t1)}, 0にある={('ベイク画像を自動で大きくしました' in t0)})")
    sq = [k for k, v in list(s1.items()) + list(s0.items()) if v and v[0] != v[1]]
    R.check("BD05.square", not sq, "ベイク画像は正方形", f"正方形でない画像: {sq}")
    return R


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-dir0", required=True)
    ap.add_argument("--grade", default=None)
    a = ap.parse_args(argv)
    R = run(os.path.abspath(a.out_dir), os.path.abspath(a.out_dir0))
    R.print_report(show=("FAIL", "WARN", "PASS"))
    if a.grade:
        R.save(a.grade)
    s = R.summary()
    print("[check_bake_detail] PASS=%d FAIL=%d WARN=%d" % (s["PASS"], s["FAIL"], s["WARN"]))
    return 1 if s["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
