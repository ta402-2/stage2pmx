# -*- coding: utf-8 -*-
"""
check_blind.py  --  「初見ステージ」(神社 shrine / ライブ会場 live / 教室 room)と「複雑ステージ」(劇場 theater / フェス会場 festival /
                    寄せ集め kitbash)の変換結果の合否を決める

    blender -b --factory-startup -P tests/check_blind.py -- --stage shrine|live|room|theater|festival|kitbash --eval <eval_*.json> --report <report.json> --grade <結果JSON>

初見ステージとは:
  tests/blind/make_*.py が「制作者が普通にやる作り方」で作った、変換ツールの作者が事前に中身を知らないつもりの大型ステージ
  (神社の境内・ライブ・クラブ・教室。各 70〜120 個の出るべき物。パーティクル・GN・コレクションインスタンス・別ファイルからのリンク・
  プロシージャル材質・カメラ/ライトなどを一通り含む)。同じフォルダの eval_*.py が、report.json の自己申告に頼らず、
  PMX を自分で読み直して「出るべき物が全部入っているか・出てはいけない物が紛れ込んでいないか・見た目が合っているか」を判定する。
  ここでは、その判定結果(JSON)を読んで、合否(PASS/FAIL)と注記(INFO)にする(s2p_testlib が numpy を使うので Blender の Python で動かす)。

合格の条件(依頼者の要求「パーツごとに手作業せず、1発で全部 PMX にする」):
  B01 出るべき物が全部 PMX に入っている(欠けなし)
  B02 出てはいけない物が入っていない(発生元のエミッタ・影だけの旗・霧の箱・下書き・ガイドなど)
  B03 見た目が元と合っている(画像・模様のベイク・単色・透明。PMX に無い『発光』『金属感』は対象外)
  B04 「手作業が必要なこと」が 0 件(1発で終わる)
  B05 PMX として正しい(自前の検証 0 件・MMD Tools の読み取り機能でも同じ内容になる)
  B06 レポートが PMX に無い性質(発光・金属)・まとめた事実を知らせている
  B07 パーツ(ボーン・非表示モーフ)が使える形になっている
  B08 プレビューがシーンのカメラの視点で、中身が写っている
  B09 PMX に入れなかった物が、理由つきでレポートに載っている
複雑ステージ(tests/blind_complex/: 複数シーン・ビューレイヤー・ヘアカーブ・ホールドアウト・数千オブジェクト・別ファイルのリンク・EXR や 16bit 画像 など)は、
  同じ B01〜B09 に加えて、そのステージ固有の確認(B11〜B14: ヘアカーブがメッシュで入る・紙吹雪・パーツが潰れない・リンク元の同名オブジェクトを取り違えない・
  16bit 画像を8bitにそろえる・影を落とさない設定が材質に反映される など)をする。
"""
import argparse
import json
import os
import sys

sys.dont_write_bytecode = True      # 成果物のフォルダに __pycache__ を作らない

COMPLEX = ("theater", "festival", "kitbash")

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_testlib as TL  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def excluded_map(rep):
    out = {}
    for e in rep.get("excluded", []):
        if isinstance(e, dict) and "object" in e:
            out[e["object"]] = e.get("reason")
    return out


def check_common(R, stage, ev, rep):
    """eval の JSON(3 種類で形が違う)を、共通の形(dict)にそろえて返す。"""
    if stage == "shrine":
        v = ev["verdict"]
        st = ev.get("structure", {})
        c = {
            "expected": v["expected_objects"], "ok": v["exported_ok"], "missing": list(v["missing"]) + list(v["partial"]),
            "extra": list(v["wrongly_included"]), "bad_look": list(v["appearance_bad_items"]),
            "valid": v["pmx_validate_problems"] == 0, "reader_diffs": v["mmd_tools_reader_diffs"],
            "rig_problems": list(st.get("morph_problems", [])) + list(st.get("materials_spanning_bones", []))
                            + list(st.get("part_bones_without_full_hide_morph", [])) + list(st.get("bones_with_no_vertices", [])),
            "n_bones": st.get("bones"), "n_morphs": st.get("morphs"), "extra_vertices": v.get("extra_vertices", 0),
        }
    elif stage == "live":
        s = ev["summary"]
        px = s["pmx"]
        xc = s.get("mmdtools_crosscheck", {})
        c = {
            "expected": s["expected_objects"], "ok": s["exported_ok"], "missing": list(s["missing"]),
            "extra": list(s["wrongly_included"]), "bad_look": list(s["wrong_appearance"]),
            "valid": not px.get("validate_problems"), "reader_diffs": (xc.get("mismatches") if xc.get("available") else None),
            "rig_problems": [], "n_bones": len(px.get("bones", [])), "n_morphs": len(px.get("morphs", [])),
            "extra_vertices": s.get("stray_vertices", 0),
        }
    elif stage in COMPLEX:
        s = ev["summary"]
        px = s["pmx"]
        xc = s.get("mmdtools_crosscheck", {})

        def _n(v):
            return len(v) if isinstance(v, (list, tuple)) else v
        c = {
            "expected": s["expected_objects"], "ok": s["exported_ok"], "missing": list(s["missing"]),
            "extra": list(s["wrongly_included"]), "bad_look": list(s["wrong_appearance"]),
            "valid": not px.get("validate_problems") and not px.get("validate_generic_problems"),
            "reader_diffs": (xc.get("mismatches") if xc.get("available") else None),
            "reader_skip_ok": "許可された省略" in str(xc.get("note", "")),       # 40万頂点を超える PMX は、MMD Tools の reader との照合を省いてよい
            "rig_problems": [], "n_bones": _n(px.get("bones")), "n_morphs": _n(px.get("morphs")),
            "extra_vertices": s.get("stray_vertices", 0),
        }
    else:
        s = ev["summary"]
        c = {
            "expected": s["expected_objects"], "ok": s["exported_ok"], "missing": list(s["missing"]) + list(s["wrong_position"]),
            "extra": list(s["wrongly_included"]) + list(s["excluded_only_materials_present"]), "bad_look": list(s["wrong_appearance"]),
            "valid": bool(s["pmx_valid"]), "reader_diffs": (None if s["readers_agree"] is None else ([] if s["readers_agree"] else ["readers_disagree"])),
            "rig_problems": [], "n_bones": s["bones"], "n_morphs": s["morphs"], "extra_vertices": 0,
            "winding_bad": list(s.get("winding_bad") or []), "count_off": list(s.get("vertex_count_off") or []),
        }
    R.check("B01.all_in", not c["missing"] and c["ok"] == c["expected"],
            "出るべき物 %d 個が全部 PMX に入っている" % c["expected"],
            "出るべき物 %d 個のうち %d 個しか正しく入っていない: %s" % (c["expected"], c["ok"], c["missing"][:8]))
    R.check("B02.nothing_extra", not c["extra"] and not c["extra_vertices"],
            "出てはいけない物は入っていない(余計な頂点 0)",
            "出てはいけない物・余計な頂点が入っている: %s(余計な頂点 %s)" % (c["extra"][:8], c["extra_vertices"]))
    R.check("B03.looks_right", not c["bad_look"], "見た目(画像・ベイク・単色・透明)が全部元と合っている",
            "見た目が合っていない: %s" % c["bad_look"][:8])
    # 作り手側の壊れた素材(リンク切れの画像)は、レポートが手作業として正しく知らせるのが正解。そのステージごとに、許す手作業を決めてある
    allowed_manual = {"kitbash": ["missing_crate.png"]}.get(stage, [])
    bad_manual = [m for m in (rep.get("manual") or []) if not any(a in m for a in allowed_manual)]
    R.check("B04.no_manual", not bad_manual,
            "『手作業が必要なこと』は 0 件(1発で終わる)" if not allowed_manual else "『手作業が必要なこと』は元から壊れている素材の分(%s)だけ" % "・".join(allowed_manual),
            "『手作業が必要なこと』が出ている: %s" % [m[:80] for m in bad_manual[:3]])
    # MMD Tools の読み取りとの照合が「できていない」(None)ことを、黙って合格にしない。
    #   S2P_NO_ORACLE=1(MMD Tools のソースが無いまま回す指定)のときだけ未実施を許し、SKIP として残す。それ以外で None なら FAIL
    reader_checked = c["reader_diffs"] is not None
    reader_ok = (c["reader_diffs"] == []) if reader_checked else (TL.NO_ORACLE or bool(c.get("reader_skip_ok")))
    R.check("B05.pmx_valid", c["valid"] and reader_ok,
            "PMX の検証 0 件・MMD Tools の読み取り機能とも一致" if reader_checked else "PMX の検証 0 件(MMD Tools の読み取りとの照合は未実施: S2P_NO_ORACLE=1 または 40万頂点超で省略してよい条件)",
            "PMX の検証または MMD Tools の読み取りとの照合に問題がある(照合できていない場合も含む): %s" % (c["reader_diffs"],))
    if not reader_checked and (TL.NO_ORACLE or c.get("reader_skip_ok")):
        R.add("B05.mmd_tools_reader", "SKIP",
              "MMD Tools の reader との突き合わせは未実施(S2P_NO_ORACLE=1。MMD Tools のソースが無いまま回している)" if TL.NO_ORACLE else
              "MMD Tools の reader との突き合わせは省略(40万頂点を超える PMX は省いてよい条件)")
    R.check("B07.rig_usable", not c["rig_problems"] and (c["n_bones"] or 0) >= 2 and (c["n_morphs"] or 0) >= 1,
            "パーツのボーン %s・非表示モーフ %s が使える形" % (c["n_bones"], c["n_morphs"]),
            "ボーン・モーフに問題がある(ボーン %s / モーフ %s): %s" % (c["n_bones"], c["n_morphs"], c["rig_problems"][:5]))
    return c


def check_complex(R, stage, ev, rep, c, warns, exm, out_dir):
    """複雑ステージ固有の確認(B11〜B14)。直前に見つかった不具合が戻らないことを見張る。"""
    s = ev["summary"]
    # B11 ヘアカーブ(新しいヘア)が、黙って落ちずにメッシュで入っている・知らされている
    no_hair_loss = not [k for k, v in exm.items() if v in ("hair_curves", "unsupported_type")]
    R.check("B11.hair_curves_in", no_hair_loss and "ヘアカーブ" in warns and "細い柱" in warns,
            "ヘアカーブ(新しいヘア)が、細い柱のメッシュとして PMX に入り、レポートが知らせている(黙って落ちていない)",
            "ヘアカーブが PMX に入っていない・知らせていない: %s" % [k for k, v in exm.items() if v in ("hair_curves", "unsupported_type")][:5])
    # B11 頂点が増えた理由(フラットシェード)が、頂点の警告に添えられている
    if (c.get("n_bones") or 0) and "頂点が" in warns and ("[注意]" in warns or "[警告]" in warns):
        R.check("B11.vertex_increase_explained", "フラットシェード" in warns and "スムーズシェード" in warns,
                "頂点が増えた理由(フラットシェード)と減らし方(スムーズシェード)を、頂点の警告に添えている",
                "頂点の警告に、増えた理由と減らし方が添えられていない")
    pmx = s.get("pmx", {})
    if stage == "theater":
        ex = (s.get("extras") or {})
        cf = ex.get("confetti_particles") or {}
        R.check("B12.confetti", cf.get("expected", 0) > 0 and cf.get("found") == cf.get("expected"),
                "紙吹雪の粒(パーティクル) %s/%s が全部入っている(開いているビューレイヤー Show の中身)" % (cf.get("found"), cf.get("expected")),
                "紙吹雪の粒が足りない: %s" % cf)
        bad = (ex.get("parts") or {}).get("bad") or []
        R.check("B12.parts_pairs", not bad and (c["n_bones"] or 0) >= 50,
                "パーツのボーン %s 本と『消_』モーフが同じ材質の集まりを指している" % c["n_bones"], "パーツのボーンとモーフが食い違う: %s" % bad[:3])
        R.check("B12.holdout", exm.get("Holdout_Patch") == "holdout" and "ホールドアウト" in warns,
                "ホールドアウトの板が PMX に入らず、理由(holdout)と『確認してほしいこと』で知らされている", "ホールドアウトの扱いが違う: %s" % exm.get("Holdout_Patch"))
    elif stage == "festival":
        share = pmx.get("largest_part_vertex_share")
        nb = (c["n_bones"] or 0)
        R.check("B12.parts_not_collapsed", nb >= 6 and (share is not None and share <= 0.8),
                "全部が1パーツに潰れていない(ボーン %s・最大のパーツが頂点の %s)" % (nb, None if share is None else "%d%%" % round(share * 100)),
                "パーツが1つに潰れている(ボーン %s・最大のパーツの頂点の割合 %s)" % (nb, share))
        R.check("B12.root_descent", "束ね用" in " ".join(rep.get("auto_fixed") or []),
                "形を持たない束ね用の親(FESTIVAL_ROOT)を割って、その下の階層をパーツにしたことを知らせている", "束ね用の親を割ったことが『自動で対応したこと』に無い")
        det = rep.get("details") or []
        R.check("B12.names_not_lost", any("UV マップ" in d.get("title", "") and len(d.get("names", [])) >= 50 for d in det),
                "本文で省略した名前(UV が無いオブジェクト 89 個など)の全部を、report.json の details と txt の付録に残している",
                "省略した名前の全部が残っていない(details=%s)" % [d.get("title", "")[:30] for d in det][:3])
        txt = ""
        for nm in ("変換レポート.txt",):
            p = os.path.join(out_dir, nm)
            if os.path.isfile(p):
                txt = open(p, encoding="utf-8-sig").read()
        R.check("B12.appendix_in_txt", "付録: 本文で省略した名前の全部" in txt, "変換レポート.txt の末尾に付録(省略した名前の全部)がある", "txt に付録が無い")
    elif stage == "kitbash":
        # 2つ以上のコレクションに入っていて片方だけレンダー無効の物は、レンダーに写るので入る(黙って落とさない)
        R.check("B12.multi_collection", "Dual_Collection_Post" not in exm,
                "2つのコレクションに入っていて片方だけレンダー無効の物(Dual_Collection_Post)を、除外していない", "Dual_Collection_Post を除外している: %s" % exm.get("Dual_Collection_Post"))
        names = [p.get("name") for p in rep.get("parts", [])]
        R.check("B12.same_name_linked", "Lib_Bench" in names and any(str(n).startswith("Lib_Bench(") for n in names),
                "別ファイルからリンクした同名のオブジェクト(Lib_Bench)を、別のパーツにしている(取り違えていない)", "同名のリンク元を1つのパーツにまとめている: %s" % [n for n in names if str(n).startswith("Lib_Bench")])
        # 16bit の PNG を8ビットにそろえた・TGA の文言
        import struct
        deep = []
        tdir = os.path.join(out_dir, "textures")
        if os.path.isdir(tdir):
            for fn in sorted(os.listdir(tdir)):
                if fn.lower().endswith(".png"):
                    with open(os.path.join(tdir, fn), "rb") as fh:
                        h = fh.read(33)
                    if len(h) >= 25 and h[:8] == b"\x89PNG\r\n\x1a\n" and h[24] == 16:
                        deep.append(fn)
        R.check("B13.no_16bit_png", not deep, "textures の PNG は全部8ビット(16ビットの PNG・EXR から変換した PNG を残していない)", "16ビットの PNG が残っている: %s" % deep[:5])
        auto = " ".join(rep.get("auto_fixed") or [])
        R.check("B13.tga_wording", "TGA" in auto and "読めない可能性が高い" not in auto.split("TGA")[1][:80],
                "TGA の文言が『MMD で読めますが、念のため PNG に変換』になっている(読めないと言っていない)", "TGA の文言が不正確: %s" % auto[auto.find("TGA") - 30:auto.find("TGA") + 90])
        R.check("B13.noncolor_noted", "Non-Color" in warns, "色に使っている画像が Non-Color の材質(NonColor_Tile_Mat)を、レポートが知らせている", "Non-Color の画像を知らせていない")
        # 影を落とさない設定(visible_shadow=False)が、材質の地面影・セルフシャドウマップ切に反映されている
        try:
            if _HERE not in sys.path:
                sys.path.insert(0, _HERE)
            root = os.path.dirname(_HERE)
            if root not in sys.path:
                sys.path.insert(0, root)
            from stage2pmx import pmx_reader
            pm = [f for f in os.listdir(out_dir) if f.endswith(".pmx")][0]
            m = pmx_reader.load(os.path.join(out_dir, pm))
            sky = [x for x in m.materials if x.name.startswith("Sky_Emission")]
            ok = bool(sky) and all((not x.ground_shadow) and (not x.self_shadow_map) for x in sky)
            R.check("B14.no_shadow_flag", ok, "影を落とさない設定の物(空のドーム)の材質は、地面影・セルフシャドウマップがオフ",
                    "空のドームの材質に影の設定が反映されていない: %s" % [(x.name, x.ground_shadow, x.self_shadow_map) for x in sky][:3])
            others = [x for x in m.materials if not x.name.startswith("Sky_Emission") and x.ground_shadow]
            R.check("B14.other_shadow_on", len(others) > 10, "ほかの材質は地面影オンのまま(影の設定を全部オフにしていない)", "ほかの材質まで地面影がオフになっている")
        except Exception as exc:  # noqa: BLE001
            R.add("B14.no_shadow_flag", "FAIL", "PMX を読めなかった: %r" % exc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["shrine", "live", "room"] + list(COMPLEX))
    ap.add_argument("--eval", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--grade", required=True)
    argv = sys.argv
    a = ap.parse_args(argv[argv.index("--") + 1:] if "--" in argv else None)
    R = TL.Results("check_blind_" + a.stage)
    ev, rep = load(a.eval), load(a.report)
    c = check_common(R, a.stage, ev, rep)
    warns = "\n".join(rep.get("warnings", []))
    exm = excluded_map(rep)
    pv = rep.get("previews") or {}

    # B06 レポートの知らせ
    R.check("B06.format_limit_noted", "発光" in warns and "金属" in warns and "再現されません" in warns,
            "PMX に無い性質(発光・金属)を使う材質を、レポートが知らせている", "発光・金属の材質があるのに、レポートが知らせていない")
    if a.stage in ("live", "room", "festival"):
        R.check("B06.parts_grouping_noted", "コレクション単位" in warns and "オブジェクト単位" in warns,
                "パーツをコレクション単位にまとめたことと、1つずつ扱う方法を『確認してほしいこと』で知らせている",
                "パーツをまとめたのに、『確認してほしいこと』で知らせていない")
    # B07 パーツ
    if a.stage == "live":
        R.check("B07.parts_not_collapsed", (c["n_bones"] or 0) >= 6,
                "全部が1パーツに潰れていない(ボーン %s・8 コレクション単位)" % c["n_bones"], "パーツが1つに潰れている(ボーン %s)" % c["n_bones"])
    if a.stage == "shrine":
        R.check("B07.part_per_object", (c["n_bones"] or 0) >= 60, "一番上の親ごとにボーンがある(ボーン %s)" % c["n_bones"],
                "パーツごとのボーンが足りない(ボーン %s)" % c["n_bones"])
    if a.stage in COMPLEX:
        check_complex(R, a.stage, ev, rep, c, warns, exm, os.path.dirname(os.path.abspath(a.report)))
    # B08 プレビュー
    view = str(pv.get("view") or "")
    R.check("B08.preview_camera", view.startswith("camera:") and all(pv.get(k) and os.path.isfile(pv[k]) for k in ("before", "after", "compare")),
            "プレビュー 3 枚がシーンのカメラ(%s)の視点で出来ている" % view, "プレビューがシーンのカメラの視点になっていない(view=%r / %s)" % (view, {k: bool(pv.get(k)) for k in ("before", "after", "compare")}))
    # B09 入れなかった物の理由
    expect = {
        "shrine": {"BushEmitter": "emitter_hidden"},
        "live": {"Confetti_Emitter": "emitter_hidden", "Light_Blocker_Flag": "camera_invisible", "Fog_Volume": "volume_only"},
        "room": {},
        "theater": {"Holdout_Patch": "holdout", "Light_Bounce_Card": "camera_invisible", "Confetti_Emitter": "emitter_hidden",
                    "Rehearsal_Boxes": "view_layer_excluded", "Backstage_Platform": "render_disabled", "Seat_Proto": "hidden"},
        "kitbash": {"Camera_Invisible_Blocker": "camera_invisible", "Petal_Emitter": "emitter_hidden", "Door_Cutter": "render_disabled",
                    "Hidden_Eye_Crate": "hidden", "Old_Lantern_v1": "view_layer_excluded"},
        "festival": {"Shadow_Blocker_0": "camera_invisible", "Tree_Emitter_West": "emitter_hidden", "Guide_Volume_0": "render_disabled",
                     "Old_Barrier_0": "hidden", "Tree_Pine": "view_layer_excluded"},
    }[a.stage]
    bad = ["%s: %r(期待 %s)" % (k, exm.get(k), v) for k, v in expect.items() if exm.get(k) != v]
    if expect:
        R.check("B09.excluded_reasons", not bad, "入れなかった物が理由つきでレポートに載っている: %s" % ", ".join("%s=%s" % kv for kv in expect.items()),
                "入れなかった物の理由が違う/載っていない: %s" % bad)
    # 注記(合否には入れない)
    if a.stage == "room" and c.get("count_off"):
        R.add("B10.vertex_count_note", "INFO", "manifest の頂点数と合わない物(文字の評価結果の差。位置・見た目は合っている): %s" % c["count_off"])
    R.save(a.grade, stage=a.stage)
    R.print_report()
    return 1 if R.summary()["FAIL"] else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.exit(code)
