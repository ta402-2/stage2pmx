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

from .i18n import T, language
from .options import VERSION

# 並べる順番もこの順(利用者が気にしやすいものを先に)
REASON_ORDER = ["hidden", "render_disabled", "camera_invisible", "holdout", "emitter_hidden", "volume_only", "view_layer_excluded", "hair_curves", "unsupported_type", "not_geometry"]
REASON_LABEL = {
    "hidden": "Hidden with the eye or monitor icon",
    "render_disabled": "Disabled in renders (camera icon)",
    "camera_invisible": "Set to be invisible to the camera (ray visibility 'Camera' is off, e.g. shadow-only objects)",
    "holdout": 'Holdout (renders as a hole; PMX cannot represent this, so it is not included)',
    "hair_curves": "Hair curves (Curves; not included because they could not be turned into a mesh. See 'Please check' for the reason)",
    "unsupported_type": 'Object types PMX cannot represent (point cloud, volume, Grease Pencil)',
    "volume_only": 'Objects made only of volume (fog, light rays). PMX cannot represent them (only a transparent box would remain), so they are not included',
    "emitter_hidden": "Emitter objects themselves. 'Show Instancer' is off, so the emitter is left out and only the instanced shapes are included",
    "view_layer_excluded": "Collection is unchecked",
    "not_geometry": "Lights, cameras, etc. (no geometry)",
}

ALPHA_LABEL = {"OPAQUE": "opaque", "VALUE": "semi-transparent", "IMAGE_ALPHA": "image transparency"}

PREVIEW_NOTE = 'Left: before conversion (as it looks in Blender). Right: after conversion (the PMX). Both are lit the same way, so they look a little different from how the stage actually looks in MMD'


def _bar(title, caption=None):
    b = "=" * 44
    out = "\n%s\n%s\n%s\n" % (b, title, b)
    if caption:
        out += caption + "\n"
    return out


def _bullets(items, empty=None):
    if not items:
        return [T("(none)") if empty is None else empty]
    out = []
    for s in items:
        lines = str(s).split("\n")
        out.append(T("- ") + lines[0])
        out.extend("  " + ln.strip() if ln.strip() else "" for ln in lines[1:])
    return out


_QUOTED = re.compile(r"『[^』]*』")
_QUOTED_EN = re.compile(r"(?<![A-Za-z0-9])'[^'\n]*'(?![A-Za-z0-9])")    # 英語の文面では名前を '…' で囲む
_DIGITS = re.compile(r"\d+(\.\d+)?")
FOLD_MIN = 5      # 同じ形の行がこの数以上あれば畳む
FOLD_SHOW = 3     # 畳むとき、先頭からこの数だけは見せる


def _quoted():
    return _QUOTED if language() == "ja" else _QUOTED_EN


def _skeleton(msg):
    """『…』の中身と数字を伏せた形。同じ種類のメッセージを同じキーにする。"""
    return _DIGITS.sub("N", _quoted().sub("『*』", str(msg).split("\n")[0]))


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
            out.append(T('(%d more lines like the one above are omitted. All the names are in the appendix at the end of this report)') % tail[i])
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
            q = _quoted().search(str(m).split("\n")[0])
            names.append(q.group(0)[1:-1] if q else str(m).split("\n")[0][:60])
        title = _quoted().sub(T("'...'"), str(ms[0]).split("\n")[0], count=1)
        out.append((title if len(title) <= 90 else title[:90] + T("..."), names))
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
        add(T("Please check: %s") % title, names)
    for title, names in fold_repeated_groups(result.get("auto_fixed", [])):
        add(T("Fixed automatically: %s") % title, names)
    for reason, names in _long_excluded_groups(result):
        add(T("Not included in the PMX [%s]") % T(REASON_LABEL.get(reason, reason)), names)
    return out


def _long_excluded_groups(result):
    """『PMXに入らなかったもの』で、名前が多すぎて本文では省略した理由ごとの、名前の全部。"""
    by = {}
    for e in result["excluded"]:
        label = e["object"] + (T(" (source shape for instances; the instances are included)") if e.get("used_as_instance_source") else "")
        by.setdefault(e["reason"], []).append(label)
    return [(r, names) for r, names in by.items() if len(names) > EXCLUDED_NAME_LIMIT]


def _kind_label(m):
    """材質の最終的な状態を一言で。"""
    k = m["kind"]
    if k == "SIMPLE_IMAGE":
        return T("image") if m.get("texture") else T("image not found, plain color")
    if k == "FLAT":
        return T("plain color")
    if k == "COMPLEX":
        return T("procedural pattern -> baked to image") if m.get("baked") else T("procedural pattern -> plain color")
    if k == "NONE":
        return T("no material")
    return k


def build_text(result):
    check = result["mode"] == "check"
    c = result["counts"]
    opts = result.get("options", {})
    no_output = (not check) and not result["pmx_files"]     # 何も書き出せなかった失敗
    L = []
    if check:
        L.append(T("stage2pmx check result (v%s)  * Read-only check. The .blend has not been changed") % VERSION)
    else:
        L.append(T("stage2pmx conversion report (v%s)") % VERSION)
    L.append("")
    status = T("Success") if result["ok"] else T("Failed (see 'Needs manual work' in this report)")
    if check:
        status = T("Check complete") if result["ok"] else T("Nothing to convert was found")
    L.append(T("Result: %s") % status)
    L.append(T("Reading order: 1) Needs manual work -> 2) Please check -> 3) How to use in MMD. Read the rest only when you need it"))
    L.append(T("Source file: %s") % (result.get("blend") or T("(unknown)")))
    L.append((T("Check report folder: %s") if check else T("Output folder: %s")) % result["out_dir"])
    if not check:
        for p in result["pmx_files"]:
            L.append(T("PMX file: %s") % p)
    L.append(T("Vertices %d / faces (triangles) %d / materials %d / textures %d / bones %d (parts + 1 root '全ての親') / morphs %d%s") % (  # noqa: i18n
        c["vertices"], c["faces"], c["materials"], c["textures"], c["bones"], c["morphs"],
        T(" (estimate if converted)") if check else ""))
    if not check:
        L.append(T("Time taken: %.1f s") % result["elapsed_sec"])
    pv = result.get("previews") or {}
    if pv.get("compare") or pv.get("before") or pv.get("after"):
        L.append(T("Preview images: %s") % ", ".join(os.path.basename(pv[k]) for k in ("compare", "before", "after") if pv.get(k)))
        L.append("  (%s)" % T(PREVIEW_NOTE))
        view = str(pv.get("view") or "")
        if view.startswith("camera:"):
            L.append(T("  (View: scene camera '%s'. Places the camera does not see cannot be checked in this preview)") % view[len("camera:"):])
        elif view == "overview":
            L.append(T("  (View: the whole stage from diagonally above. For stages enclosed by walls and a ceiling, such as rooms, the inside may not be visible)"))
    n_man = len(result["manual"])
    n_warn = len(result["warnings"])
    L.append("")
    if n_man == 0 and n_warn == 0:
        L.append(T("There is nothing that needs manual work or checking. You can load it in MMD as is.") if not check else
                 T("No notable problems. Press 'Convert to PMX'."))
    else:
        L.append(T("Needs manual work: %d / Please check: %d") % (n_man, n_warn))
        if check and n_man:
            L.append(T("-> You can fix these first and check again, or just press 'Convert to PMX' (the affected materials will be a plain color)"))

    # 利用者が動く必要のあるものを先頭に出す（自動で対応したことは件数が多くなりやすいので後ろ）
    L.append(_bar(T("Needs manual work"), T(
        "(These could not be fixed automatically. Left as is, the model will look different in MMD. Fix the .blend in Blender and convert again. "
        "If you do not use Blender, pass this section to the person who made the stage)") if n_man else None))
    L.extend(_bullets(result["manual"]))

    L.append(_bar(T("Please check"), T(
        "(These were handled automatically, but the appearance may have changed. Look at it in MMD and fix only what bothers you)") if n_warn else None))
    L.extend(_bullets(fold_repeated(result["warnings"])))

    if not check and not no_output:
        L.append(_bar(T("How to use in MMD")))
        pmx0 = os.path.basename(result["pmx_files"][0]) if result["pmx_files"] else "(PMX)"
        L.append(T("- Loading: in MMD, choose 'File' -> 'Load model' and select %s (keep the textures folder next to the PMX).") % pmx0)
        if opts.get("part_bones", True):
            L.append(T("- Moving parts: in 'Bone Manipulation', choose the display frame 'パーツ' ('パーツ1', 'パーツ2', ... when there are more than 50), select the bone of the part you want, then move or rotate it. "  # noqa: i18n
                       "Moving '全ての親' moves the whole stage. After moving, press 'Register' to record it on the frame."))
        else:
            L.append(T("- No per-part bones were created. Only the whole stage ('全ての親') can be moved."))  # noqa: i18n
        if opts.get("part_morphs", True):
            L.append(T("- Hiding parts: open 'Other' in 'Facial Manipulation' and set the '%s...' slider of the part to 1.0 to make that part disappear "
                       "(set it back to 0 to restore it; 'Register' records it on the frame). Names are shortened, so look up the original names in the 'Parts list' below.") % "消_")  # noqa: i18n
        else:
            L.append(T("- No morphs for hiding parts were created."))
        if opts.get("part_bones", True) or opts.get("part_morphs", True):
            L.append(T("- MMD limits bone and morph names to 15 half-width (7 full-width) characters (the name field of VMD motions), so long names are shortened. The 'Parts list' below shows the original names."))
        if len(result["pmx_files"]) > 1:
            L.append(T("- The heavy stage was split into %d PMX files. Load all of them in MMD at the same position (the origin) to reproduce the original stage.") % len(result["pmx_files"]))

    L.append(_bar(T("Handled automatically when you convert (no need to read)") if check else T("Fixed automatically (no need to read)"),
                  T("(A record of what was done. You do not need to read it)") if result["auto_fixed"] else None))
    L.extend(_bullets(fold_repeated(result["auto_fixed"])))

    L.append(_bar(T("Not included in the PMX")))
    if result["excluded"]:
        by = {}
        for e in result["excluded"]:
            label = e["object"] + (T(" (source shape for instances; the instances are included)") if e.get("used_as_instance_source") else "")
            by.setdefault(e["reason"], []).append(label)
        for reason in sorted(by, key=lambda r: REASON_ORDER.index(r) if r in REASON_ORDER else 99):
            names = by[reason]
            L.append(T("[%s] %d item(s)") % (T(REASON_LABEL.get(reason, reason)), len(names)))
            L.append("  " + T(", ").join(names[:EXCLUDED_NAME_LIMIT]) + (T(" and %d more (all the names are in the appendix at the end of this report)") % (len(names) - EXCLUDED_NAME_LIMIT) if len(names) > EXCLUDED_NAME_LIMIT else ""))
        if not opts.get("include_hidden") and any(r in by for r in ("hidden", "render_disabled", "camera_invisible", "emitter_hidden", "view_layer_excluded")):
            L.append(T("* To include hidden objects too, turn on 'Include hidden objects' in 'Advanced settings'."))
    else:
        L.append(T("(none)"))

    n_parts = len(result["parts"])
    off = []
    if not opts.get("part_bones", True):
        off.append(T("bones"))
    if not opts.get("part_morphs", True):
        off.append(T("morphs"))
    L.append(_bar(T("Parts list (%d)%s") % (n_parts, (T(" * %s: off") % T(" and ").join(off)) if off else "")))
    for p in result["parts"]:
        extra = []
        if p.get("bone_name"):
            extra.append(T("bone '%s'") % p["bone_name"])
        if p.get("morph_name"):
            extra.append(T("hide morph '%s'") % p["morph_name"])
        L.append(T("- %s  vertices %d  %s%s") % (p["name"], p["vertex_count"], " / ".join(extra),
                                      ("  [%s]" % p["pmx_file"]) if len(result["pmx_files"]) > 1 or check else ""))
        if p["source_objects"] and (len(p["source_objects"]) > 1 or p["source_objects"][0] != p["name"]):
            L.append(T("    Objects included: ") + T(", ").join(p["source_objects"][:12]) + (T(" and %d more") % (len(p["source_objects"]) - 12) if len(p["source_objects"]) > 12 else ""))

    L.append(_bar(T("Material list (%d)") % len(result["materials"]),
                  T("* Materials are ordered 'opaque -> image transparency -> semi-transparent' (this keeps transparency from overlapping wrongly in MMD)")))
    for m in result["materials"]:
        flags = [_kind_label(m), T(ALPHA_LABEL.get(m["alpha_mode"], m["alpha_mode"]))]
        L.append(T("%3d  %s  [%s]  faces %d  %s") % (m["pmx_index"], m["pmx_name"], " / ".join(flags), m["face_count"],
                                              (T("image: ") + m["texture"]) if m["texture"] else T("no image")))

    if result.get("textures"):
        L.append(_bar(T("Texture map (name in the PMX textures folder <- source)")))
        for t in result["textures"]:
            L.append(T("- %s <- %s") % (t["file"], t["source"]))

    if not check:
        L.append(_bar(T("Read-back check (the exported PMX was read again to verify it)")))
        rb = result["readback"]
        if no_output:
            L.append(T("The PMX could not be written, so it was not checked."))
        else:
            L.append(T("Result: %s") % (T("no problems") if rb["ok"] else T("problems found")))
            L.extend(_bullets(rb["problems"], empty=""))
    # 付録: 本文で「ほか N 件」と省略した名前の全部
    appendix = collect_details(result)
    if appendix:
        L.append(_bar(T("Appendix: all names omitted above"),
                      T("(All the names for the places marked as 'more' and omitted in the text. The same content is in 'details' in report.json)")))
        for d in appendix:
            L.append(T("* %s (%d)") % (d["title"], len(d["names"])))
            L.append("  " + T(", ").join(d["names"]))
    L.append(_bar(T("Glossary")))
    L.append(T("- Part = the piece under one top-level parent object / Material = a Blender material / "
               "Bake = turning a procedurally computed pattern into an image / Morph = an MMD facial expression (here, a slider that hides things)"))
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
    name = T("check_report.txt") if result["mode"] == "check" else T("conversion_report.txt")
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
