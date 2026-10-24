# -*- coding: utf-8 -*-
"""
report.py
---------
変換レポート.txt（診断レポート.txt）と report.json を書き出す。
txt は Windows のメモ帳でも文字化けしないよう UTF-8 BOM 付きで保存する。

report.json の形（C のテストと __init__.py が読む）:
  version, ok, mode("convert"|"check"), blend, out_dir, pmx_files, elapsed_sec,
  counts{vertices,faces,materials,textures,bones,morphs},
  parts[{name,pmx_file,bone_index,morph_index,source_objects,vertex_count, (追加)bone_name,morph_name}],
  materials[{pmx_file,pmx_index,pmx_name,part,source_material,kind,texture,baked,alpha_mode,face_count, (追加)parts[],texture_source,alpha_value,double_sided}],
  (part は材質を使うパーツ名。ボーン・モーフを両方オフにして材質をまとめたときは最初のパーツで、全部は parts[] に入る),
  excluded[{object,reason}], auto_fixed[], warnings[], manual[], readback{ok,problems},
  previews{before,after (追加)compare,engine},
  (追加) model_name, file_stem, options{}, info{}, files[{pmx_file,vertices,faces,sha256}], textures[{file,source,kind}],
         written_files{PMXファイル名: sha256}(前回までに書いた PMX の指紋。手直しされた PMX を上書き・削除しないための記録),
         written_textures[ファイル名](前回までに textures/ に書いた画像。利用者が置いた別のファイルを上書きしないための記録),
         run_id(画面から実行したときの識別子。古い report.json を今回の結果と取り違えないため)
"""

import json
import os
import re

from .options import VERSION

# 並べる順番もこの順(利用者が気にしやすいものを先に)
REASON_ORDER = ["hidden", "render_disabled", "camera_invisible", "holdout", "emitter_hidden", "volume_only", "view_layer_excluded", "hair_curves", "unsupported_type", "not_geometry"]
REASON_LABEL = {
    "hidden": "目/モニターのアイコンで非表示",
    "render_disabled": "レンダー無効(カメラのアイコン)",
    "camera_invisible": "カメラから見えない設定(レイの可視性『カメラ』オフ。影だけ落とす物など)",
    "holdout": "ホールドアウト(レンダーでは穴になる物。PMXでは表せないので入れていません)",
    "hair_curves": "ヘアカーブ(Curves。メッシュにできなかったため入っていません。理由は『確認してほしいこと』にあります)",
    "unsupported_type": "PMXで表せない種類の物(ポイントクラウド・ボリューム・グリースペンシル)",
    "volume_only": "ボリューム(霧・光線)だけでできた物。PMXでは表せない(透明な箱が残るだけ)ので入れていません",
    "emitter_hidden": "複製の発生元(エミッタ)の本体。『インスタンサーを表示』オフなので本体は入れず、複製した形だけ入れています",
    "view_layer_excluded": "コレクションのチェックを外している",
    "not_geometry": "ライト・カメラなど(形が無いもの)",
}

ALPHA_LABEL = {"OPAQUE": "不透明", "VALUE": "半透明", "IMAGE_ALPHA": "画像の透明部分"}

PREVIEW_NOTE = "左が変換前(Blender の見た目)、右が変換後(PMX の見た目)。光の当て方を同じにしてあるので、MMD での実際の見た目とは少し違います"


def _bar(title, caption=None):
    b = "=" * 44
    out = "\n%s\n%s\n%s\n" % (b, title, b)
    if caption:
        out += caption + "\n"
    return out


def _bullets(items, empty="(なし)"):
    if not items:
        return [empty]
    out = []
    for s in items:
        lines = str(s).split("\n")
        out.append("・" + lines[0])
        out.extend("  " + ln.strip() if ln.strip() else "" for ln in lines[1:])
    return out


_QUOTED = re.compile(r"『[^』]*』")
_DIGITS = re.compile(r"\d+(\.\d+)?")
FOLD_MIN = 5      # 同じ形の行がこの数以上あれば畳む
FOLD_SHOW = 3     # 畳むとき、先頭からこの数だけは見せる


def _skeleton(msg):
    """『…』の中身と数字を伏せた形。同じ種類のメッセージを同じキーにする。"""
    return _DIGITS.sub("N", _QUOTED.sub("『*』", str(msg).split("\n")[0]))


def fold_repeated(items, show=FOLD_SHOW, min_group=FOLD_MIN):
    """同じ形のメッセージが多いとき、先頭の数件だけ見せて残りは「ほかN件」にまとめる(txt 用。report.json は全件)。
    並びは元の順のまま、グループの最初の位置に畳んだ結果を置く。"""
    groups = {}
    for i, m in enumerate(items):
        groups.setdefault(_skeleton(m), []).append(i)
    skip = set()
    tail = {}
    for key, idx in groups.items():
        if len(idx) >= min_group:
            skip.update(idx[show:])
            tail[idx[show - 1]] = len(idx) - show
    out = []
    for i, m in enumerate(items):
        if i in skip:
            continue
        out.append(m)
        if i in tail:
            out.append("(↑ 直前の行と同じ種類のものが、ほか %d 件あります。省略しています。名前の全部は、このレポートの末尾の付録にあります)" % tail[i])
    return out


def fold_repeated_groups(items, min_group=FOLD_MIN):
    """fold_repeated で畳まれた(省略された)種類ごとに、(代表の文の1行目, 『…』の名前の全部) を返す。"""
    groups = {}
    for m in items:
        groups.setdefault(_skeleton(m), []).append(m)
    out = []
    for key, ms in groups.items():
        if len(ms) < min_group:
            continue
        names = []
        for m in ms:
            q = _QUOTED.search(str(m).split("\n")[0])
            names.append(q.group(0)[1:-1] if q else str(m).split("\n")[0][:60])
        title = _QUOTED.sub("〇〇", str(ms[0]).split("\n")[0], count=1)
        out.append((title if len(title) <= 90 else title[:90] + "…", names))
    return out


EXCLUDED_NAME_LIMIT = 40


def collect_details(result):
    """付録に載せる『本文で省略した名前の全部』の一覧 [{"title","names"}]。変換中に集めたもの(result["details"])に、
    畳んだ同じ種類のメッセージの名前・多すぎて省いた『入らなかったもの』の名前を足す(同じ題名は1回だけ)。"""
    out = list(result.get("details") or [])
    have = {d["title"] for d in out}

    def add(title, names):
        if names and title not in have:
            have.add(title)
            out.append({"title": title, "names": list(names)})

    for title, names in fold_repeated_groups(result.get("warnings", [])):
        add("確認してほしいこと: " + title, names)
    for title, names in fold_repeated_groups(result.get("auto_fixed", [])):
        add("自動で対応したこと: " + title, names)
    for reason, names in _long_excluded_groups(result):
        add("PMXに入らなかったもの [%s]" % REASON_LABEL.get(reason, reason), names)
    return out


def _long_excluded_groups(result):
    """『PMXに入らなかったもの』で、名前が多すぎて本文では省略した理由ごとの、名前の全部。"""
    by = {}
    for e in result["excluded"]:
        label = e["object"] + ("(複製の元の形。複製した形は入っています)" if e.get("used_as_instance_source") else "")
        by.setdefault(e["reason"], []).append(label)
    return [(r, names) for r, names in by.items() if len(names) > EXCLUDED_NAME_LIMIT]


def _kind_label(m):
    """材質の最終的な状態を一言で。"""
    k = m["kind"]
    if k == "SIMPLE_IMAGE":
        return "画像" if m.get("texture") else "画像が見つからず単色"
    if k == "FLAT":
        return "単色"
    if k == "COMPLEX":
        return "計算で作った模様→画像にベイク" if m.get("baked") else "計算で作った模様→単色"
    if k == "NONE":
        return "材質なし"
    return k


def build_text(result):
    check = result["mode"] == "check"
    c = result["counts"]
    opts = result.get("options", {})
    no_output = (not check) and not result["pmx_files"]     # 何も書き出せなかった失敗
    L = []
    if check:
        L.append("stage2pmx チェック結果 (v%s)  ※読み取りだけの診断です。.blend は変更していません" % VERSION)
    else:
        L.append("stage2pmx 変換レポート (v%s)" % VERSION)
    L.append("")
    status = "成功" if result["ok"] else "失敗(このレポートの『手作業が必要なこと』を確認してください)"
    if check:
        status = "チェック完了" if result["ok"] else "対象が見つかりませんでした"
    L.append("結果: %s" % status)
    L.append("読む順番: ①手作業が必要なこと → ②確認してほしいこと → ③MMD での使い方。それ以降は、必要なときだけ見てください")
    L.append("元ファイル: %s" % (result.get("blend") or "(不明)"))
    L.append("%s: %s" % ("診断レポートの保存先" if check else "出力フォルダ", result["out_dir"]))
    if not check:
        for p in result["pmx_files"]:
            L.append("PMXファイル: %s" % p)
    L.append("頂点 %d / 面(三角形) %d / 材質 %d / テクスチャ %d / ボーン %d(パーツ分+全ての親1) / モーフ %d%s" % (
        c["vertices"], c["faces"], c["materials"], c["textures"], c["bones"], c["morphs"],
        "(変換した場合の見込み)" if check else ""))
    if not check:
        L.append("所要時間: %.1f秒" % result["elapsed_sec"])
    pv = result.get("previews") or {}
    if pv.get("compare") or pv.get("before") or pv.get("after"):
        L.append("プレビュー画像: %s" % ", ".join(os.path.basename(pv[k]) for k in ("compare", "before", "after") if pv.get(k)))
        L.append("  (%s)" % PREVIEW_NOTE)
        view = str(pv.get("view") or "")
        if view.startswith("camera:"):
            L.append("  (視点: シーンのカメラ『%s』。カメラに写らない場所は、このプレビューでは確認できません)" % view[len("camera:"):])
        elif view == "overview":
            L.append("  (視点: ステージ全体を斜め上から。部屋のように壁・天井で囲まれたステージでは、中が写らないことがあります)")
    n_man = len(result["manual"])
    n_warn = len(result["warnings"])
    L.append("")
    if n_man == 0 and n_warn == 0:
        L.append("手作業が必要なこと・確認してほしいことはありません。そのままMMDで読み込めます。" if not check else
                 "目立った問題はありません。『PMXに変換』を押してください。")
    else:
        L.append("手作業が必要なこと: %d件 / 確認してほしいこと: %d件" % (n_man, n_warn))
        if check and n_man:
            L.append("→ 先に直してもう一度チェックするか、そのまま『PMXに変換』してもかまいません(その部分は単色になります)")

    # 利用者が動く必要のあるものを先頭に出す（自動で対応したことは件数が多くなりやすいので後ろ）
    L.append(_bar("手作業が必要なこと", (
        "(自動では直せなかったことです。このままだと MMD で見た目が元と違います。Blender で .blend を直して、もう一度変換してください。"
        "Blender を触らない人は、この欄をステージを作った人に渡してください)") if n_man else None))
    L.extend(_bullets(result["manual"]))

    L.append(_bar("確認してほしいこと", (
        "(自動で対応しましたが、見た目が変わるかもしれないことです。MMD で見て、気になる所だけ直してください)") if n_warn else None))
    L.extend(_bullets(fold_repeated(result["warnings"])))

    if not check and not no_output:
        L.append(_bar("MMD での使い方"))
        pmx0 = os.path.basename(result["pmx_files"][0]) if result["pmx_files"] else "(PMX)"
        L.append("・読み込み: MMD の『ファイル』→『モデル読み込み』で %s を選びます(textures フォルダは PMX と同じ場所に置いたまま)。" % pmx0)
        if opts.get("part_bones", True):
            L.append("・パーツを動かす: 『ボーン操作』で表示枠『パーツ』(50個を超えるときは『パーツ1』『パーツ2』…)を選び、動かしたいパーツのボーンを選んで、移動・回転します。"
                     "『全ての親』を動かすとステージ全体が動きます。動かしたら『登録』を押してフレームに記録します。")
        else:
            L.append("・パーツごとのボーンは作っていません。動かせるのはステージ全体(『全ての親』)だけです。")
        if opts.get("part_morphs", True):
            L.append("・パーツを隠す: 『表情操作』の『その他』を開き、隠したいパーツの『%s…』のスライダーを 1.0 にすると、そのパーツが消えます"
                     "(0 に戻すと元通り。『登録』でフレームに記録できます)。名前は短く切ってあるので、元の名前は下の『パーツ一覧』で探してください。" % "消_")
        else:
            L.append("・パーツを消すモーフは作っていません。")
        if opts.get("part_bones", True) or opts.get("part_morphs", True):
            L.append("・ボーン名・モーフ名は MMD の仕様(VMD モーションの名前欄)で半角15文字(全角7文字)までなので、長い名前は短く切っています。元の名前との対応は下の『パーツ一覧』にあります。")
        if len(result["pmx_files"]) > 1:
            L.append("・重いステージを %d 個の PMX に分けました。MMD で全部を同じ位置(原点)に読み込むと、元のステージが再現されます。" % len(result["pmx_files"]))

    L.append(_bar("変換すると自動で対応すること(読まなくてOK)" if check else "自動で対応したこと(読まなくてOK)",
                  "(何をしたかの記録です。読まなくて大丈夫です)" if result["auto_fixed"] else None))
    L.extend(_bullets(fold_repeated(result["auto_fixed"])))

    L.append(_bar("PMXに入らなかったもの"))
    if result["excluded"]:
        by = {}
        for e in result["excluded"]:
            label = e["object"] + ("(複製の元の形。複製した形は入っています)" if e.get("used_as_instance_source") else "")
            by.setdefault(e["reason"], []).append(label)
        for reason in sorted(by, key=lambda r: REASON_ORDER.index(r) if r in REASON_ORDER else 99):
            names = by[reason]
            L.append("[%s] %d個" % (REASON_LABEL.get(reason, reason), len(names)))
            L.append("  " + "、".join(names[:EXCLUDED_NAME_LIMIT]) + (" ほか%d個(全部の名前は、このレポートの末尾の付録にあります)" % (len(names) - EXCLUDED_NAME_LIMIT) if len(names) > EXCLUDED_NAME_LIMIT else ""))
        if not opts.get("include_hidden") and any(r in by for r in ("hidden", "render_disabled", "camera_invisible", "emitter_hidden", "view_layer_excluded")):
            L.append("※ 隠したものも入れたいときは、『詳細設定』の『隠したものも含める』をオンにしてください。")
    else:
        L.append("(なし)")

    n_parts = len(result["parts"])
    off = []
    if not opts.get("part_bones", True):
        off.append("ボーン")
    if not opts.get("part_morphs", True):
        off.append("モーフ")
    L.append(_bar("パーツ一覧(%d)%s" % (n_parts, ("※%sはオフです" % "・".join(off)) if off else "")))
    for p in result["parts"]:
        extra = []
        if p.get("bone_name"):
            extra.append("ボーン『%s』" % p["bone_name"])
        if p.get("morph_name"):
            extra.append("非表示モーフ『%s』" % p["morph_name"])
        L.append("・%s  頂点%d  %s%s" % (p["name"], p["vertex_count"], " / ".join(extra),
                                      ("  [%s]" % p["pmx_file"]) if len(result["pmx_files"]) > 1 or check else ""))
        if p["source_objects"] and (len(p["source_objects"]) > 1 or p["source_objects"][0] != p["name"]):
            L.append("    含まれるオブジェクト: " + "、".join(p["source_objects"][:12]) + (" ほか%d個" % (len(p["source_objects"]) - 12) if len(p["source_objects"]) > 12 else ""))

    L.append(_bar("材質一覧(%d)" % len(result["materials"]),
                  "※ 材質は『不透明 → 画像の透明部分 → 半透明』の順に並べています(MMD で透明の前後関係が崩れにくくなります)"))
    for m in result["materials"]:
        flags = [_kind_label(m), ALPHA_LABEL.get(m["alpha_mode"], m["alpha_mode"])]
        L.append("%3d  %s  [%s]  面%d  %s" % (m["pmx_index"], m["pmx_name"], " / ".join(flags), m["face_count"],
                                              ("画像: " + m["texture"]) if m["texture"] else "画像なし"))

    if result.get("textures"):
        L.append(_bar("テクスチャの対応表(PMXの textures フォルダ内の名前 ← 元)"))
        for t in result["textures"]:
            L.append("・%s ← %s" % (t["file"], t["source"]))

    if not check:
        L.append(_bar("読み戻し検証(書き出したPMXを読み直して確認)"))
        rb = result["readback"]
        if no_output:
            L.append("PMX を書き出せなかったので、検証していません。")
        else:
            L.append("結果: %s" % ("問題なし" if rb["ok"] else "問題あり"))
            L.extend(_bullets(rb["problems"], empty=""))
    # 付録: 本文で「ほか N 件」と省略した名前の全部
    appendix = collect_details(result)
    if appendix:
        L.append(_bar("付録: 本文で省略した名前の全部",
                      "(本文で『ほか N 件』と省略した所の、名前の全部です。report.json の details にも同じ内容があります)"))
        for d in appendix:
            L.append("■ %s(%d件)" % (d["title"], len(d["names"])))
            L.append("  " + "、".join(d["names"]))
    L.append(_bar("用語メモ"))
    L.append("・パーツ = 一番上の親オブジェクト1つ分の部品 / 材質 = Blender のマテリアル / "
             "ベイク = 計算で作った模様を画像にする処理 / モーフ = MMD の表情(ここでは『消す』スライダー)")
    return "\n".join(x for x in L) + "\n"


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    return str(o)


def save(out_dir, result):
    """変換レポート.txt(診断レポート.txt) と report.json を書く。戻り値 (txt_path, json_path)。"""
    os.makedirs(out_dir, exist_ok=True)
    result["details"] = collect_details(result)        # 省略した名前の全部を report.json にも残す
    name = "診断レポート.txt" if result["mode"] == "check" else "変換レポート.txt"
    txt_path = os.path.join(out_dir, name)
    with open(txt_path, "w", encoding="utf-8-sig") as f:
        f.write(build_text(result))
    json_path = os.path.join(out_dir, "report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=_json_default)
    return txt_path, json_path


def read_previous(out_dir):
    """前回の report.json を読む(無い・壊れているときは None)。"""
    p = os.path.join(out_dir, "report.json")
    try:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None
