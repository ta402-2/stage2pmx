# -*- coding: utf-8 -*-
"""
report.py
---------
日本語レポート(変換レポート.txt / 診断レポート.txt)と report.json / check_report.json を書き出す。
txt は Windowsのメモ帳でも文字化けしないよう UTF-8 BOM付きで保存する。
"""

import json
import os

from . import analyze


def _write_bom_text(path, text):
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write(text)


def _section(title):
    bar = "=" * 40
    return f"\n{bar}\n{title}\n{bar}\n"


def build_convert_report_text(result, model_name):
    lines = []
    lines.append("stage2pmx 変換レポート")
    lines.append(f"対象モデル名: {model_name}")

    lines.append(_section("概要"))
    lines.append(f"出力先フォルダ: {result['out_dir']}")
    lines.append(f"書き出したPMX: {result['pmx_path']}")
    lines.append(f"頂点数(Blender上での概算): {result['vertex_count']}")
    lines.append(f"材質数: {result['material_count']}")
    lines.append(f"所要時間: {result['elapsed']:.1f}秒")

    v = result["vertex_count"]
    if v > analyze.VERTEX_DANGER:
        lines.append(
            f"[警告] 頂点数が{analyze.VERTEX_DANGER}を超えています。MMD本体で重く動作が不安定になる可能性が高いです。"
        )
    elif v > analyze.VERTEX_WARN:
        lines.append(
            f"[注意] 頂点数が{analyze.VERTEX_WARN}を超えています。MMD本体での動作が重くなる場合があります。"
        )

    if result.get("verify"):
        vdata = result["verify"]
        lines.append("")
        lines.append(
            f"読み戻し検証(実際に書き出したPMXファイルを読み直した値): 頂点{vdata['vertex_count']} / 材質{vdata['material_count']} / "
            f"ボーン{vdata['bone_count']} / テクスチャ{len(vdata['textures'])}"
        )
        lines.append(
            "  (注: PMXの頂点数が上の「Blender上での概算」より多くなるのは正常です。"
            "法線やUVの境界でBlenderの1頂点がPMXでは複数頂点に分かれるためです)"
        )
        missing_tex = [t["path"] for t in vdata["textures"] if not t["exists"]]
        if missing_tex:
            lines.append(f"[警告] PMXが参照しているが実在しないテクスチャ: {', '.join(missing_tex)}")
        expected_parts = set(result.get("parts", []))
        exported_mats = set(vdata["material_names"])
        missing_from_pmx = sorted(m for m in result.get("materials", []) if m not in exported_mats)
        if missing_from_pmx:
            lines.append(
                "[警告] 書き出されるはずだったのにPMXに入っていない材質があります: " + ", ".join(missing_from_pmx)
            )

    lines.append(_section("自動で直したこと"))
    if result["actions"]:
        for a in result["actions"]:
            lines.append(f"・{a}")
    else:
        lines.append("(なし)")

    lines.append(_section("要確認"))
    if result["warnings"]:
        for w in result["warnings"]:
            lines.append(f"・{w}")
    else:
        lines.append("(なし)")

    lines.append(_section("直せなかったこと(手動対応が必要です)"))
    if result["unfixable"]:
        for u in result["unfixable"]:
            lines.append(f"・{u}")
    else:
        lines.append("(なし)")

    if result.get("excluded_hidden"):
        lines.append(_section("非表示のため変換対象から除外したオブジェクト"))
        lines.append("「隠したオブジェクトも含める」をオンにすると変換対象に含められます。")
        for n in result["excluded_hidden"]:
            lines.append(f"・{n}")

    if result.get("excluded_viewlayer"):
        lines.append(_section("ビューレイヤーから除外されているため対象にできないオブジェクト"))
        lines.append("コレクションのチェックボックスを外している等の理由で、そもそも読み込まれていません。")
        for n in result["excluded_viewlayer"]:
            lines.append(f"・{n}")

    if result.get("info_only"):
        lines.append(_section("参考情報: PMXに入らないオブジェクト"))
        lines.append("ライト・カメラなどはMMDの仕組み上PMXに含まれません。")
        for n in result["info_only"]:
            lines.append(f"・{n}")

    lines.append(_section("書き出したオブジェクト一覧(PMXに含まれるもの)"))
    for n in result.get("parts", []):
        lines.append(f"・{n}")

    lines.append(_section("材質一覧"))
    for n in result.get("materials", []):
        lines.append(f"・{n}")

    return "\n".join(lines) + "\n"


def build_check_report_text(diag, options):
    lines = []
    lines.append("stage2pmx チェック結果(読み取り専用の診断です。.blendは変更していません)")

    cl = diag["classification"]
    lines.append(_section("概要"))
    lines.append(f"変換対象になる見込みのオブジェクト: {len(cl['targets'])}個")
    lines.append(f"頂点数(概算、現状のまま): {diag['vertex_estimate']}")
    lines.append(f"マテリアル数: {len(diag['materials'])}")

    v = diag["vertex_estimate"]
    if v > analyze.VERTEX_DANGER:
        lines.append(f"[警告] 頂点数が{analyze.VERTEX_DANGER}を超えています。")
    elif v > analyze.VERTEX_WARN:
        lines.append(f"[注意] 頂点数が{analyze.VERTEX_WARN}を超えています。")

    lines.append(_section("このツールで自動的に直せる見込みの問題"))
    any_fix = False
    for name, m in diag["materials"].items():
        if m["base"]["kind"] == "COMPLEX":
            any_fix = True
            lines.append(f"・マテリアル'{name}': 複雑な見た目のため、画像にベイク(焼き込み)して使います")
        if m["base"]["kind"] == "SIMPLE_IMAGE" and m["base"]["mapping_node"] is not None:
            any_fix = True
            lines.append(f"・マテリアル'{name}': Mapping(UV変換)ノードの効果をUVに焼き込みます")
    for e in cl["targets"]:
        if e["type"] in {"CURVE", "SURFACE", "FONT", "META"}:
            any_fix = True
            lines.append(f"・'{e['name']}': {e['type']}はメッシュに変換します")
        if e["is_collection_instance"] or e["is_particle_instancer"]:
            any_fix = True
            lines.append(f"・'{e['name']}': インスタンスを実体化します")
    if not any_fix:
        lines.append("(目立った問題は見つかりませんでした)")

    lines.append(_section("要確認(そのまま変換すると見た目が変わる可能性がある箇所)"))
    any_warn = False
    for name, m in diag["materials"].items():
        if m["warnings"]:
            any_warn = True
            for w in m["warnings"]:
                lines.append(f"・マテリアル'{name}': {w}")
        if m["alpha"]["mode"] != "OPAQUE":
            any_warn = True
            lines.append(f"・マテリアル'{name}': 透過があります({m['alpha']['mode']})")
    if not any_warn:
        lines.append("(なし)")

    lines.append(_section("非表示のため既定では対象外のオブジェクト"))
    if cl["excluded_hidden"]:
        for e in cl["excluded_hidden"]:
            lines.append(f"・{e['name']}")
    else:
        lines.append("(なし)")

    lines.append(_section("ビューレイヤー除外のため対象にできないオブジェクト"))
    if cl["excluded_viewlayer"]:
        for e in cl["excluded_viewlayer"]:
            lines.append(f"・{e['name']}")
    else:
        lines.append("(なし)")

    lines.append(_section("対象オブジェクト一覧"))
    for e in cl["targets"]:
        lines.append(f"・{e['name']} ({e['type']})")

    return "\n".join(lines) + "\n"


def save_convert_report(out_dir, result, model_name):
    os.makedirs(out_dir, exist_ok=True)
    txt_path = os.path.join(out_dir, "変換レポート.txt")
    _write_bom_text(txt_path, build_convert_report_text(result, model_name))

    json_path = os.path.join(out_dir, "report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return txt_path, json_path


def save_check_report(out_dir, diag, options):
    os.makedirs(out_dir, exist_ok=True)
    txt_path = os.path.join(out_dir, "診断レポート.txt")
    _write_bom_text(txt_path, build_check_report_text(diag, options))

    # 「PMXに変換」の成否判定は report.json の有無で行う(__init__.py参照)。
    # チェックだけする機能のJSONを同じファイル名にすると、直前にチェックだけ実行した
    # 際の古いファイルを「変換が成功した」と誤認してしまうため、別名で保存する。
    json_safe = {
        "vertex_estimate": diag["vertex_estimate"],
        "targets": [e["name"] for e in diag["classification"]["targets"]],
        "excluded_hidden": [e["name"] for e in diag["classification"]["excluded_hidden"]],
        "excluded_viewlayer": [e["name"] for e in diag["classification"]["excluded_viewlayer"]],
        "materials": {
            name: {
                "kind": m["base"]["kind"],
                "alpha_mode": m["alpha"]["mode"],
                "warnings": m["warnings"],
            }
            for name, m in diag["materials"].items()
        },
    }
    json_path = os.path.join(out_dir, "check_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_safe, f, ensure_ascii=False, indent=2)
    return txt_path, json_path
