# -*- coding: utf-8 -*-
"""
check_review_cases.py  --  レビューで見つかった問題(make_review_stage.py のシーン)が、直ったままになっているかの判定

    blender -b --factory-startup -P tests/check_review_cases.py -- --case rv_multislot --out-dir <変換の出力> --grade <JSON>

case ごとの判定(どれも「黙って壊れない」ことの確認):
  rv_multislot  ベイクが要る材質がスロット1以降・2つ・UV無しにあっても、ベイク画像が真っ黒にならず、各面の下の画素が黒くない
  rv_names      PMX の材質名が重複しない(Wood / Wood / Wood.001)/ テクスチャのファイル名が Windows の予約名(aux, CON, nul, COM1, lpt3)にならない
  rv_glass      Glass・Refraction は半透明、Holdout・Transparent だけは透明、Translucent は不透明のまま、ボリュームだけの物は入れない(excluded)
  rv_instances  中身が空の土台のインスタンスが入り「面が無い」警告が出ない / コレクションインスタンスの中の「レンダー無効」の仮の形は入らない / ヘアは警告
  rv_lib        リンク元の .blend が無いとき、黙って消さずに「手作業が必要」に出す(ローカルのオブジェクトは入る)
  rv_scale      1e-4 倍・入れ子の小さい形は入り、本当に大きさ0のものだけ警告つきで除かれる
  rv_coords     極端に大きいステージ(PMX の座標 5000 超)に注意が出る
  rv_corrupt    壊れた画像はそのままコピーせず(textures に入れず)「手作業が必要」に出す。ほかの画像は影響を受けない
終了コード: 0=OK, 1=NG
"""

import argparse
import json
import os
import sys

import bpy
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_testlib as TL  # noqa: E402

RESERVED = {"CON", "PRN", "AUX", "NUL"} | {"COM%d" % i for i in range(1, 10)} | {"LPT%d" % i for i in range(1, 10)}


def load_image_array(path):
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
    finally:
        bpy.data.images.remove(img)
    return buf.reshape(h, w, 4)


def pmx_material_ranges(raw):
    """各材質が使う三角形の範囲 [(start, end)](面は材質ごとに連続して並ぶ)"""
    out, cur = [], 0
    for m in raw["materials"]:
        n = m["index_count"] // 3
        out.append((cur, cur + n))
        cur += n
    return out


def run(case, out_dir, grade_path, log_path=None):
    R = TL.Results("check_review_cases:" + case)
    rp = os.path.join(out_dir, "report.json")
    if not os.path.isfile(rp):
        R.add("RV00.report", "FAIL", "report.json が無い: %s" % rp)
        return R
    rep = json.load(open(rp, encoding="utf-8"))
    R.check("RV00.ok", rep.get("ok") is True, "変換は成功(ok=true)", "変換が成功していない: %s" % rep.get("manual"))
    pmxs = [os.path.join(out_dir, os.path.basename(p)) for p in rep.get("pmx_files", [])]
    raw = TL.parse_pmx_raw(pmxs[0]) if pmxs and os.path.isfile(pmxs[0]) else None
    R.check("RV00.pmx", raw is not None and raw["eof_ok"], "PMX を末尾まで読めた", "PMX が無い/末尾が合わない")
    if raw is None:
        return R
    if log_path and os.path.isfile(log_path):
        txt = open(log_path, encoding="utf-8", errors="replace").read()
        R.check("RV00.no_traceback", "Traceback (most recent call last)" not in txt, "変換のログに Traceback が無い", "変換のログに Traceback がある")
    mats = {m["pmx_name"]: m for m in rep["materials"]}
    names = [m["name"] for m in raw["materials"]]
    R.check("RV00.mat_names_unique", len(set(names)) == len(names), "PMX の材質名が重複しない(%d個)" % len(names),
            "PMX の材質名が重複している: %s" % sorted({n for n in names if names.count(n) > 1}))
    warns = "\n".join(rep.get("warnings", []))
    manual = "\n".join(rep.get("manual", []))
    counts = rep["counts"]

    if case == "rv_multislot":
        R.check("RV01.no_manual", not rep["manual"], "手作業は無い", "手作業が出ている: %s" % rep["manual"][:2])
        R.check("RV01.no_far_warning", "非常に大きい" not in warns, "普通の大きさのステージで「非常に大きい」の注意が出ていない", "普通のステージで大きさの注意が出ている")
        ranges = pmx_material_ranges(raw)
        faces = np.asarray(raw["faces"])
        uvs = np.asarray(raw["uvs"])
        for mname in ("BrickProc", "NoiseProc", "CheckerGroup", "VoronoiProc"):
            m = mats.get(mname)
            if m is None:
                R.add("RV01.%s" % mname, "FAIL", "材質 %s が report に無い" % mname)
                continue
            R.check("RV01.%s.baked" % mname, m["baked"] and m["texture"], "%s はベイクされて画像になった" % mname, "%s がベイクされていない: baked=%s texture=%s" % (mname, m["baked"], m["texture"]))
            if not m["texture"]:
                continue
            ip = os.path.join(out_dir, m["texture"].replace("/", os.sep))
            if not os.path.isfile(ip):
                R.add("RV01.%s.file" % mname, "FAIL", "ベイク画像が無い: %s" % ip)
                continue
            arr = load_image_array(ip)
            rgb = arr[..., :3]
            R.check("RV01.%s.not_black" % mname, float(rgb.max()) > 0.05 and float(rgb.mean()) > 0.02,
                    "%s: ベイク画像は黒くない(平均 %.3f / 最大 %.3f)" % (mname, rgb.mean(), rgb.max()),
                    "%s: ベイク画像が真っ黒(平均 %.4f / 最大 %.4f)" % (mname, rgb.mean(), rgb.max()))
            R.check("RV01.%s.varied" % mname, float(rgb.std()) > 0.02, "%s: ベイク画像に模様がある(ばらつき %.3f)" % (mname, rgb.std()), "%s: ベイク画像が一色(ばらつき %.4f)" % (mname, rgb.std()))
            # 各面の下の画素(UV の重心)が黒くないこと = UV が空でなく、面と画像が対応している
            pi = [i for i, mm in enumerate(raw["materials"]) if mm["name"] == mname]
            if not pi:
                continue
            a, b = ranges[pi[0]]
            tri = faces[a:b]
            # 面の中の何点か(重心・頂点寄り・辺の中点)を見て、どれか1点でも黒くなければその面は「黒くない」(模様の黒い線に当たっても誤判定しない)
            h, w = arr.shape[:2]
            bary = np.array([[1 / 3, 1 / 3, 1 / 3], [0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6],
                             [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
            tri_uv = uvs[tri]                                   # (n,3,2) PMX の UV (v は反転済み)
            pts = np.einsum("kj,njc->nkc", bary, tri_uv)        # (n,7,2)
            x = np.clip((pts[..., 0] * w).astype(int), 0, w - 1)
            y = np.clip(((1.0 - pts[..., 1]) * h).astype(int), 0, h - 1)    # 画像の行0 が下
            under = arr[y, x, :3].max(axis=2)                   # (n,7)
            frac = float((under.max(axis=1) > 0.02).mean())
            R.check("RV01.%s.under_faces" % mname, frac >= 0.95, "%s: 面の下の画素は %.0f%% が黒くない" % (mname, frac * 100), "%s: 面の下の画素が黒い(黒くないのは %.0f%%)" % (mname, frac * 100))
            span = np.ptp(uvs[np.unique(tri.reshape(-1))], axis=0)
            R.check("RV01.%s.uv_spread" % mname, bool((span > 0.05).all()), "%s: UV が広がっている(%.2f, %.2f)" % (mname, span[0], span[1]), "%s: UV が空/つぶれている(広がり %.3f, %.3f)" % (mname, span[0], span[1]))
        for mname, want in (("Red", (0.9, 0.1, 0.1)), ("Green", (0.1, 0.7, 0.2))):
            m = [x for x in raw["materials"] if x["name"] == mname]
            want_enc = tuple(TL.srgb_encode(c) for c in want)       # 既定では単色は sRGB(画面で見える値)に直して書く
            R.check("RV01.%s.flat" % mname, bool(m) and mats[mname]["kind"] == "FLAT" and TL.near_rgb(m[0]["diffuse"][:3], want_enc, 0.05),
                    "%s は単色のまま" % mname, "%s が単色でない/色が違う" % mname)

    elif case == "rv_names":
        wood = [n for n in names if n.startswith("Wood")]
        R.check("RV02.wood_count", len(wood) == 3, "Wood 系の材質が3つ(重複を番号で解消)", "Wood 系の材質の数が違う: %s" % wood)
        bad = []
        for t in raw["textures"]:
            base = t.replace("\\", "/").split("/")[-1]
            stem = base.split(".")[0]
            if stem.upper() in RESERVED:
                bad.append(t)
        R.check("RV02.no_reserved_texture", not bad, "テクスチャのファイル名に Windows の予約名が無い(%d枚)" % len(raw["textures"]), "予約名のテクスチャがある: %s" % bad)
        miss = [t for t in raw["textures"] if not os.path.isfile(os.path.join(out_dir, t.replace("\\", os.sep)))]
        R.check("RV02.textures_exist", not miss and len(raw["textures"]) >= 6, "テクスチャは全部実在する", "テクスチャが無い: %s" % miss[:3])
        stems = {os.path.splitext(os.path.basename(t.replace("\\", "/")))[0].lower().rstrip("_") for t in raw["textures"]}
        R.check("RV02.reserved_images_kept", {"aux", "con", "nul", "com1", "lpt3"} <= stems, "予約名だった5枚の画像は、名前を変えて全部出力された", "予約名の画像が欠けている: %s" % sorted(stems))

    elif case == "rv_glass":
        R.check("RV03.no_manual", not rep["manual"], "手作業は無い", "手作業が出ている: %s" % rep["manual"][:2])
        want = {"GlassBSDF": 0.3, "RefractionBSDF": 0.3, "HoldoutOnly": 0.0, "TransparentOnly": 0.0, "TranslucentBSDF": 1.0}
        by_name = {m["name"]: m for m in raw["materials"]}
        for nm, a in want.items():
            m = by_name.get(nm)
            R.check("RV03.%s.alpha" % nm, m is not None and abs(m["diffuse"][3] - a) < 0.02,
                    "%s: PMX のアルファ %.2f" % (nm, a), "%s: PMX のアルファが違う(期待 %.2f / 実際 %s)" % (nm, a, None if m is None else round(m["diffuse"][3], 3)))
        # ボリューム(霧・光線の箱)だけの物は、PMX では何も表せないので入れない(透明な箱が残らない)。excluded に理由つきで載る
        ex_vol = [e for e in rep.get("excluded", []) if e.get("object") == "P_VolumeOnly"]
        R.check("RV03.volume_excluded", "VolumeOnly" not in by_name and bool(ex_vol) and ex_vol[0].get("reason") == "volume_only",
                "ボリュームだけの物は PMX に入れず、excluded に volume_only で載っている", "ボリュームだけの物の扱いが違う(材質あり=%s / excluded=%s)" % ("VolumeOnly" in by_name, ex_vol))
        R.check("RV03.holdout_warned", "Holdout" in warns and "HoldoutOnly" in warns, "Holdout の材質を警告している", "Holdout の警告が無い")
        fixed = "\n".join(rep.get("auto_fixed", []))
        R.check("RV03.glass_noted", "GlassBSDF" in fixed and "RefractionBSDF" in fixed, "ガラスの半透明近似を記録している", "ガラスの近似の記録が無い")

    elif case == "rv_instances":
        R.check("RV04.vertices", counts["vertices"] == 172, "頂点 172 = 草のインスタンス 5×24 + 資産のインスタンス 2×24 + 毛の土台 4(仮の形は入らない)",
                "頂点数が違う(期待 172 / 実際 %d)。仮の形が入った/インスタンスが落ちた可能性" % counts["vertices"])
        R.check("RV04.no_noface_warning", "には面が無い" not in warns, "土台に面が無くても「面が無い」の警告が出ない(インスタンスは入っている)", "土台に対して「面が無い」の警告が出ている")
        R.check("RV04.hair_warned", "ヘア" in warns and "HairBase" in warns, "ヘアは PMX に入らないことを警告している", "ヘアの警告が無い")
        ex = {e["object"]: e for e in rep["excluded"]}
        px = ex.get("asset_collision_proxy")
        R.check("RV04.proxy_excluded", px is not None and px["reason"] == "render_disabled" and not px.get("used_as_instance_source"),
                "レンダー無効の仮の形は『レンダー無効』で除外に載り、「複製された形は入っています」とは書かれない", "仮の形の除外の載り方が違う: %s" % px)
        ap = ex.get("asset_part")
        R.check("RV04.part_is_source", ap is not None and ap.get("used_as_instance_source") is True, "実際に使った元の形は『複製の元』として載る", "複製の元の載り方が違う: %s" % ap)
        R.check("RV04.base_not_excluded", "GrassBase" not in ex, "インスタンスを出している土台は除外に載らない", "土台が除外に載っている")

    elif case == "rv_lib":
        R.check("RV05.manual", "リンク元のファイル" in manual and "lib.blend" in manual, "リンク元が見つからないことを「手作業が必要」に出している", "リンク切れの手作業が出ていない: %s" % rep["manual"])
        R.check("RV05.local_kept", counts["vertices"] == 24, "ローカルの立方体は入っている(頂点 24)", "頂点数が違う(%d)" % counts["vertices"])

    elif case == "rv_scale":
        R.check("RV06.vertices", counts["vertices"] == 72, "小さい形も入っている(Tiny 24 + ChildSmall 24 + Normal 24 = 72)", "頂点数が違う(期待 72 / 実際 %d)。小さい形が落ちた可能性" % counts["vertices"])
        parts = {p["name"] for p in rep["parts"]}
        R.check("RV06.parts", parts == {"Tiny", "ParentSmall", "Normal"}, "パーツは Tiny / ParentSmall / Normal", "パーツが違う: %s" % sorted(parts))
        zero = [w for w in rep["warnings"] if "大きさ0" in w]
        R.check("RV06.zero_warned", len(zero) == 1 and "FlatZero" in zero[0], "本当に大きさ0の FlatZero だけが警告つきで除かれた", "大きさ0の警告が想定と違う: %s" % zero)

    elif case == "rv_coords":
        R.check("RV07.far_warned", "ステージが非常に大きい" in warns, "極端に大きいステージを警告している", "大きさの警告が出ていない")
        xs = np.asarray(raw["positions"])[:, 0]
        R.check("RV07.coord", float(np.abs(xs).max()) > 5000, "PMX の座標は 5000 を超えている(%.0f)" % float(np.abs(xs).max()), "座標が想定と違う")

    elif case == "rv_corrupt":
        R.check("RV08.manual", "corrupt.png" in manual, "壊れた画像を「手作業が必要」に出している", "壊れた画像の手作業が出ていない: %s" % rep["manual"])
        tex_files = os.listdir(os.path.join(out_dir, "textures")) if os.path.isdir(os.path.join(out_dir, "textures")) else []
        R.check("RV08.not_copied", "corrupt.png" not in tex_files, "壊れた画像は textures にコピーされていない", "壊れた画像が textures にコピーされている")
        R.check("RV08.good_kept", "good.png" in tex_files, "ほかの(正しい)画像は出力されている", "正しい画像が出力されていない: %s" % tex_files)
        bad = mats.get("BadImage")
        R.check("RV08.bad_flat", bad is not None and not bad["texture"], "壊れた画像の材質は単色(画像なし)", "壊れた画像の材質が画像を参照している")

    else:
        R.add("RV99.case", "FAIL", "不明な case: %s" % case)
    return R


def main():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grade", required=True)
    ap.add_argument("--log", default=None)
    a = ap.parse_args(rest)
    R = run(a.case, os.path.abspath(a.out_dir), a.grade, a.log)
    R.save(a.grade)
    R.print_report()
    return 1 if R.summary()["FAIL"] else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.exit(code)
