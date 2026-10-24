# -*- coding: utf-8 -*-
"""
check_preview.py  --  変換前後のプレビュー画像(preview.py)の中身の判定

    blender -b --factory-startup -P tests/check_preview.py -- --out-dir <変換の出力> --grade <JSON> [--min-iou 0.6]

確かめること:
  P01 3枚(プレビュー_変換前/変換後/比較.png)が実在し、report.json の previews と一致し、画像として読める(横960(縦長のカメラなら縦540)・変換前後は同じ大きさ / 比較は左右に並んだ大きさ)
  P02 どの画像も真っ白・真っ黒・一色ではない(模様がある)
  P03 変換前と変換後は同じ背景色(同じ光・同じ世界)で、描かれている形の輪郭が重なる(前景の IoU が min-iou 以上)。
      PMX の座標・面の向きの戻し方を間違えると、形が別の場所に出る/裏返るので、ここで分かる
  P04 比較画像の左半分は変換前、右半分は変換後と一致し、上にラベルの帯がある
  P05 カメラの計算(frame_camera): いろいろな点の集まりが、画面の端を超えず(-1〜1)、どれかの端にほぼ接する(ぎりぎりまで大きく写る)
  P06 ラベルの描画(draw_text)が画素を書く
  P07 シーンのカメラ(あれば)の視点: camera_coverage(カメラに写る点の割合)が、前・後ろ・画角の外・平行投影・大きさの付いたカメラで正しい
終了コード: 0=OK, 1=NG
"""

import argparse
import importlib.util
import json
import os
import sys

import bpy
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_testlib as TL  # noqa: E402

PKG = os.environ.get("S2P_ADDON_DIR") or os.environ.get("S2P_PKG") or os.path.join(os.path.dirname(_HERE), "stage2pmx")


def load_rgba(path):
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
    finally:
        bpy.data.images.remove(img)
    return buf.reshape(h, w, 4)[::-1]          # 行0 が上になるよう並べ直す


def foreground(arr, thr=0.06):
    bg = np.median(np.concatenate([arr[:6, :6, :3].reshape(-1, 3), arr[-6:, -6:, :3].reshape(-1, 3),
                                   arr[:6, -6:, :3].reshape(-1, 3), arr[-6:, :6, :3].reshape(-1, 3)]), axis=0)
    d = np.abs(arr[..., :3] - bg).max(axis=2)
    return d > thr, bg


def load_preview_module():
    spec = importlib.util.spec_from_file_location("s2p_preview_under_test", os.path.join(PKG, "preview.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def unit_tests(R):
    pv = load_preview_module()
    rng = np.random.RandomState(7)
    cases = {
        "平たい広いステージ": np.concatenate([rng.uniform([-40, -30, 0], [40, 30, 0.5], (500, 3)), rng.uniform([-5, -5, 0], [5, 5, 12], (200, 3))]),
        "縦長の塔": rng.uniform([-1, -1, 0], [1, 1, 30], (400, 3)),
        "原点から遠い小さな物": rng.uniform([1000, -500, 20], [1003, -498, 22], (100, 3)),
        "巨大(数km)": rng.uniform([-3000, -2000, 0], [3000, 2000, 80], (300, 3)),
        "1点だけ": np.array([[3.0, 4.0, 5.0]]),
        "細い線": np.stack([np.linspace(0, 50, 100), np.zeros(100), np.zeros(100)], axis=1),
    }
    for name, pts in cases.items():
        cam = pv.frame_camera(pts)
        x0, x1, y0, y1 = pv.project_extent(pts, cam)
        inside = max(abs(x0), abs(x1), abs(y0), abs(y1)) <= 1.0001
        R.check("P05.fit.%s" % name, inside, "%s: 全部の点が画面に入る(範囲 x %.2f..%.2f / y %.2f..%.2f)" % (name, x0, x1, y0, y1),
                "%s: 画面からはみ出す(範囲 x %.3f..%.3f / y %.3f..%.3f)" % (name, x0, x1, y0, y1))
        if len(pts) > 2:
            tight = max(abs(x0), abs(x1), abs(y0), abs(y1)) >= 0.80
            R.check("P05.tight.%s" % name, tight, "%s: ぎりぎりまで大きく写る" % name, "%s: 小さく写りすぎ(最大 %.2f)" % (name, max(abs(x0), abs(x1), abs(y0), abs(y1))), level="WARN")
        R.check("P05.finite.%s" % name, np.isfinite(list(cam["location"])).all() and cam["distance"] > 0 and cam["near"] < cam["far"],
                "%s: カメラの値が有限・near < far" % name, "%s: カメラの値が不正" % name)
    # NaN が混ざっていても落ちない
    bad = np.array([[0, 0, 0], [1, 1, 1], [np.nan, 0, 0], [np.inf, 1, 1]], dtype=float)
    try:
        pv.frame_camera(bad)
        R.add("P05.nan", "PASS", "NaN/無限大が混ざっていてもカメラを計算できる")
    except Exception as exc:  # noqa: BLE001
        R.add("P05.nan", "FAIL", "NaN が混ざるとカメラの計算で落ちる: %s" % exc)
    # シーンのカメラ(camera_coverage): 写る点の割合
    ident = np.eye(4)
    ht = (0.5, 0.28)
    pts = np.array([[0, 0, -10.0], [0, 0, 10.0], [100.0, 0, -10.0], [4.0, 2.0, -10.0], [0, 0, -0.5]])
    # 原点から -Z を向くカメラ: 前方(中央)は写る・真後ろは写らない・画角の外は写らない・画角の端の内側は写る
    cov = pv.camera_coverage(pts, ident, ht)
    R.check("P07.coverage_persp", abs(cov - 0.6) < 1e-9, "透視: 前方の点と画角の端の内側の点と手前の点は写り、真後ろ・画角の外は写らない(割合 %.2f)" % cov,
            "透視の写る割合が違う(期待 0.60 / 実際 %.3f)" % cov)
    R.check("P07.coverage_near", pv.camera_coverage(np.array([[0, 0, -0.05]]), ident, ht, near=0.1) == 0.0, "クリップ開始(near)より手前の点は写らない", "near より手前の点が写る扱いになっている")
    moved = np.eye(4)
    moved[:3, 3] = [0, 0, 5.0]
    R.check("P07.coverage_moved", pv.camera_coverage(np.array([[0, 0, 0.0]]), moved, ht) == 1.0 and pv.camera_coverage(np.array([[0, 0, 9.0]]), moved, ht) == 0.0,
            "カメラの位置を動かした分だけ写る範囲も動く", "カメラの位置が写る範囲に反映されていない")
    scaled = np.eye(4) * 3.0
    scaled[3, 3] = 1.0
    R.check("P07.coverage_scale_free", abs(pv.camera_coverage(pts, scaled, ht) - 0.6) < 1e-9, "カメラに大きさ(スケール)が付いていても写り方は変わらない",
            "カメラのスケールで写る割合が変わってしまう")
    rot = np.array([[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1.0]])     # カメラの後ろ向き(z)が -X のほうを向く = +X 方向を見る
    R.check("P07.coverage_rotated", pv.camera_coverage(np.array([[10.0, 0, 0], [-10.0, 0, 0]]), rot, ht) == 0.5, "カメラを回すと、見ている方向の点だけが写る", "カメラの向きが写る範囲に反映されていない")
    orth = pv.camera_coverage(np.array([[1.0, 0.5, -5.0], [3.0, 0, -5.0], [0, 0, 5.0]]), ident, None, ortho_half=(2.0, 1.0))
    R.check("P07.coverage_ortho", abs(orth - 1 / 3) < 1e-9, "平行投影: 範囲の中の点だけが写る(割合 %.2f)" % orth, "平行投影の写る割合が違う(期待 0.33 / 実際 %.3f)" % orth)
    R.check("P07.coverage_empty", pv.camera_coverage(np.zeros((0, 3)), ident, ht) == 0.0, "点が無いときは 0", "点が無いときの扱いが違う")
    # ラベル
    canvas = np.zeros((40, 400, 4), dtype=np.float32)
    pv.draw_text(canvas, "BEFORE (BLENDER)", 10, 5, 3, 1.0)
    R.check("P06.draw_text", float(canvas[..., :3].sum()) > 100, "ラベルが書ける", "ラベルが何も書かれない")


def run(out_dir, min_iou, skip_bg=False, bg_tol=0.03):
    R = TL.Results("check_preview")
    unit_tests(R)
    rp = os.path.join(out_dir, "report.json")
    rep = json.load(open(rp, encoding="utf-8")) if os.path.isfile(rp) else None
    names = {"before": "プレビュー_変換前.png", "after": "プレビュー_変換後.png", "compare": "プレビュー_比較.png"}
    paths = {k: os.path.join(out_dir, v) for k, v in names.items()}
    R.check("P01.files", all(os.path.isfile(p) and os.path.getsize(p) > 1000 for p in paths.values()), "3枚のプレビュー画像がある", "プレビュー画像が足りない: %s" % sorted(os.listdir(out_dir)))
    if not all(os.path.isfile(p) for p in paths.values()):
        return R
    pv = (rep or {}).get("previews", {})
    R.check("P01.report", all(pv.get(k) and os.path.abspath(pv[k]) == os.path.abspath(paths[k]) for k in names), "report.json の previews が実際のファイルを指している",
            "report.json の previews が実際のファイルと違う: %s" % pv)
    img = {k: load_rgba(p) for k, p in paths.items()}
    b, a, c = img["before"], img["after"], img["compare"]
    bh, bw = b.shape[:2]
    R.check("P01.size", b.shape == a.shape and ((bw == 960 and 160 <= bh <= 1080) or (bh == 540 and 160 <= bw <= 960)),
            "変換前後は同じ大きさ(%dx%d。横長のカメラは横 960・縦長は縦 540)" % (bw, bh), "変換前後の大きさが揃っていない/想定外: %s %s" % (b.shape, a.shape))
    R.check("P01.compare_size", c.shape[1] >= bw * 2 and c.shape[0] > bh, "比較画像は左右に並んだ大きさ(%dx%d)" % (c.shape[1], c.shape[0]), "比較画像の大きさが変: %s" % (c.shape,))
    for k, arr in (("before", b), ("after", a)):
        R.check("P02.%s_varied" % k, float(arr[..., :3].std()) > 0.03, "%s: 一色ではない(ばらつき %.3f)" % (k, arr[..., :3].std()), "%s: ほぼ一色(ばらつき %.4f)" % (k, arr[..., :3].std()))
        R.check("P02.%s_exposure" % k, 0.05 < float(arr[..., :3].mean()) < 0.95, "%s: 真っ黒・真っ白ではない(平均 %.2f)" % (k, arr[..., :3].mean()), "%s: 真っ黒/真っ白(平均 %.3f)" % (k, arr[..., :3].mean()))
    mb, bgb = foreground(b)
    ma, bga = foreground(a)
    if skip_bg:
        # 空のドーム(発光の大きな球)が視界の背景を覆うステージ: 変換前は発光で明るく、変換後(PMX に発光は無い)は光を受けた普通の面になるので、背景色は揃わない(format-limit)
        R.add("P03.same_background", "INFO", "背景色の一致は見ない(--skip-bg-check: 発光する空のドームが背景を覆うステージ。%s / %s)" % (np.round(bgb, 2), np.round(bga, 2)))
    else:
        R.check("P03.same_background", float(np.abs(bgb - bga).max()) < bg_tol, "同じ背景色(%s / %s)" % (np.round(bgb, 2), np.round(bga, 2)), "背景色が違う(光・世界が揃っていない): %s / %s" % (np.round(bgb, 2), np.round(bga, 2)))
    R.check("P03.has_foreground", mb.mean() > 0.01 and ma.mean() > 0.01, "どちらにも形が写っている(前景 %.1f%% / %.1f%%)" % (mb.mean() * 100, ma.mean() * 100), "形が写っていない(前景 %.2f%% / %.2f%%)" % (mb.mean() * 100, ma.mean() * 100))
    inter = float((mb & ma).sum())
    union = float((mb | ma).sum())
    iou = inter / union if union else 0.0
    R.check("P03.iou", iou >= min_iou, "変換前と変換後の形の輪郭が重なる(IoU %.2f)" % iou, "変換前と変換後の形がずれている(IoU %.2f < %.2f)。座標・向きの戻し方を確認" % (iou, min_iou))
    # 比較画像: 左=変換前、右=変換後、上にラベルの帯
    h, w = b.shape[:2]
    bar = c.shape[0] - h
    gap = c.shape[1] - 2 * w
    left, right = c[bar:, :w, :3], c[bar:, w + gap:, :3]
    R.check("P04.left", float(np.abs(left - b[..., :3]).mean()) < 0.01, "比較画像の左半分は変換前と一致", "比較画像の左半分が変換前と違う")
    R.check("P04.right", float(np.abs(right - a[..., :3]).mean()) < 0.01, "比較画像の右半分は変換後と一致", "比較画像の右半分が変換後と違う")
    band = c[:bar, :, :3]
    R.check("P04.band", float(band.mean()) < 0.35 and float(band.max()) > 0.9, "上にラベルの帯がある(暗い帯に白い文字)", "ラベルの帯が見当たらない(平均 %.2f / 最大 %.2f)" % (band.mean(), band.max()))
    return R


def main():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grade", required=True)
    ap.add_argument("--min-iou", type=float, default=0.6)
    ap.add_argument("--skip-bg-check", action="store_true")
    ap.add_argument("--bg-tol", type=float, default=0.03, help="背景色の許す差(既定 0.03。壁で囲まれた劇場のように、絵の縁が壁の模様(ベイクした平均色)になるステージ用に広げる)")
    a = ap.parse_args(rest)
    R = run(os.path.abspath(a.out_dir), a.min_iou, a.skip_bg_check, a.bg_tol)
    R.save(a.grade)
    R.print_report()
    return 1 if R.summary()["FAIL"] else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.exit(code)
