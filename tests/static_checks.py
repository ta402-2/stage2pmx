# -*- coding: utf-8 -*-
"""
static_checks.py  --  stage2pmx パッケージのソースを「動かさずに」点検する

    blender -b --factory-startup -P tests/static_checks.py -- <stage2pmx フォルダ> --grade <結果JSON>

点検すること:
  S01 構成        必須ファイルが揃っている / v0.1 の遺物(mmd_bridge.py, convert.py)が残っていない / __pycache__ が無い
  S02 MMD Tools   import・属性参照・importlib での読み込み・アドオン有効化のどれでも mmd_tools / opencc に触れていない
  S03 構文        Python 3.9 でコンパイルできる(= 3.11 でも動く構文)/ 3.12 以降でしか使えない書き方(f文字列内の同じ引用符、
                  type 文など)が無い。Blender 4.2 は Python 3.11
  S04 古い/消えたAPI  Blender 4.1 以降で消えた API(use_auto_smooth, calc_normals_split など)の使用
  S05 開発者のパス  /Users/… や scratchpad など、開発環境の絶対パスの埋め込み
  S06 バージョン  blender_manifest.toml / options.VERSION / bl_info が 0.2.2 でそろっている
  S10 英語が既定  利用者向けの日本語の文字列リテラルが残っていない(docstring と i18n_ja.py、batch.py の _JA は除く。公式 Extensions の規約)
  S11 翻訳の鍵   T("...") の英語と、画面の name/description/text/bl_label の英語が、i18n_ja.py の辞書にある(日本語 Blender で訳が出る)
  S07 拡張機能    blender_manifest.toml の必須項目と、blender --command extension validate の結果
  S08 ランチャー  旧 tools/ が残っていない(.bat/.command の点検は check_launchers.py)
"""

import argparse
import ast
import io
import json
import os
import re
import subprocess
import sys
import tokenize

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_testlib as TL  # noqa: E402

REQUIRED = ["__init__.py", "blender_manifest.toml", "cli.py", "pmx_model.py", "pmx_writer.py", "pmx_reader.py", "collect.py", "materials.py", "parts.py",
            "build.py", "analyze.py", "report.py", "preview.py", "images.py", "bake.py", "i18n.py", "i18n_ja.py"]
LEFTOVERS = ["mmd_bridge.py", "convert.py"]
REMOVED_API = [
    (r"\buse_auto_smooth\b", "Mesh.use_auto_smooth は Blender 4.1 で削除(4.2 で AttributeError)"),
    (r"\bcalc_normals_split\b", "Mesh.calc_normals_split は Blender 4.1 で削除"),
    (r"\bfree_normals_split\b", "Mesh.free_normals_split は Blender 4.1 で削除"),
    (r"BLENDER_EEVEE_NEXT", "BLENDER_EEVEE_NEXT は 4.2 だけの名前(5.0 で BLENDER_EEVEE に戻る)。hasattr/バージョン分岐が必要"),
    (r"\bscene\.node_tree\b", "scene.node_tree は Blender 5.0 で削除(compositing_node_group)"),
    (r"\.use_nodes\b", "Material/World.use_nodes は Blender 6.0 で削除予定。getattr/setattr(x, 'use_nodes', …) か hasattr で守る"),
]
JP_CHARS = re.compile(r"[ぁ-んァ-ン一-龥]")


def i18n_scan(pkg):
    """S07/S09: 日本語の文字列リテラルの残り(docstring・i18n_ja.py・batch.py の _JA は除く)と、辞書に無い英語の鍵。"""
    import importlib.util
    JA = {}
    ja_path = os.path.join(pkg, "i18n_ja.py")
    if os.path.isfile(ja_path):
        spec = importlib.util.spec_from_file_location("s2p_i18n_ja_for_check", ja_path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        JA = dict(getattr(m, "JA", {}))
    jp_hits, missing = [], []
    for base in sorted(os.listdir(pkg)):
        if not base.endswith(".py") or base == "i18n_ja.py":
            continue
        f = os.path.join(pkg, base)
        try:
            tree = ast.parse(open(f, encoding="utf-8").read(), filename=f)
        except SyntaxError:
            continue
        skip = set()
        src_lines = open(f, encoding="utf-8").read().splitlines()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                b = node.body
                if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
                    skip.add(id(b[0].value))          # docstring
            if base == "batch.py" and isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_JA" for t in node.targets):
                for sub in ast.walk(node.value):
                    skip.add(id(sub))                 # batch.py 自前の日本語辞書
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and JP_CHARS.search(node.value) and id(node) not in skip:
                ln = src_lines[node.lineno - 1] if 0 < node.lineno <= len(src_lines) else ""
                if "noqa: i18n" not in ln:          # PMX に書く固定の名前など、訳してはいけない文字列は行末に  # noqa: i18n  と書く
                    jp_hits.append(f"{base}:{node.lineno}")
            if isinstance(node, ast.Call):
                fn = node.func
                fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if fname == "T" and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    if node.args[0].value not in JA:
                        missing.append(f"{base}:{node.lineno} T({node.args[0].value[:40]!r})")
                if base == "__init__.py":
                    for kw in node.keywords:
                        v = kw.value
                        if kw.arg in ("name", "description", "text") and isinstance(v, ast.Constant) and isinstance(v.value, str) \
                                and v.value.strip() and v.value not in JA:
                            missing.append(f"{base}:{node.lineno} {kw.arg}={v.value[:40]!r}")
            if base == "__init__.py" and isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id in ("bl_label", "bl_description") and isinstance(node.value, ast.Constant) \
                            and isinstance(node.value.value, str) and node.value.value not in JA:
                        missing.append(f"{base}:{node.lineno} {t.id}={node.value.value[:40]!r}")
    return jp_hits, missing


DEV_PATHS = [r"/Users/", r"/private/", r"scratchpad", r"C:\\\\Users", r"S2P_MMD_TOOLS_PATH"]


def strip_comments_and_docstrings(src):
    """コメントと docstring を落とした文字列(正規表現で誤検出しないため)。失敗したら元の文字列"""
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)):
                body = node.body
                if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
                    body[0].value.value = ""
        code = ast.unparse(tree)
        return code
    except Exception:  # noqa: BLE001
        return src


def mmd_refs(tree):
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if "mmd_tools" in a.name or a.name.split(".")[0] == "opencc":
                    hits.append((node.lineno, f"import {a.name}"))
        elif isinstance(node, ast.ImportFrom):
            if node.module and ("mmd_tools" in node.module or node.module.split(".")[0] == "opencc"):
                hits.append((node.lineno, f"from {node.module} import ..."))
        elif isinstance(node, ast.Attribute):
            if node.attr == "mmd_tools" or node.attr.startswith("mmd_tools"):
                hits.append((node.lineno, f".{node.attr}(bpy.ops.mmd_tools など)"))
        elif isinstance(node, ast.Call):
            fn = ""
            if isinstance(node.func, ast.Attribute):
                fn = node.func.attr
            elif isinstance(node.func, ast.Name):
                fn = node.func.id
            if fn in ("import_module", "__import__", "enable", "load_module", "find_spec"):
                for a in node.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str) and ("mmd" in a.value.lower() or a.value.startswith("opencc")):
                        hits.append((node.lineno, f"{fn}({a.value!r})"))
        elif isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str) and "mmd_tools" in node.slice.value:
                hits.append((node.lineno, f"[{node.slice.value!r}]"))
    return hits


def fstring_nested_quote_hits(src):
    """Python 3.12 以降でしか書けない f文字列(同じ種類の引用符を { } の中で使う)を見つける。3.12 以降のトークナイザが必要"""
    if sys.version_info < (3, 12):
        return None
    hits = []
    stack = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            name = tokenize.tok_name.get(tok.type, "")
            if name == "FSTRING_START":
                q = tok.string.lstrip("rRbBfFuU")
                if stack and stack[-1][0] and q[0] == stack[-1][0][0] and len(q) == 1 and len(stack[-1][0]) == 1:
                    hits.append(tok.start[0])
                stack.append((q, tok.start[0]))
            elif name == "FSTRING_END":
                if stack:
                    stack.pop()
            elif name == "STRING" and stack:
                q = tok.string.lstrip("rRbBuU")
                outer = stack[-1][0]
                if q[:1] == outer[:1] and len(outer) == 1:
                    hits.append(tok.start[0])
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []
    return sorted(set(hits))


def main():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("pkg")
    ap.add_argument("--grade", default=None)
    ap.add_argument("--version", default="0.2.2")
    a = ap.parse_args(rest)
    pkg = os.path.abspath(a.pkg)
    R = TL.Results("static_checks")

    files = sorted(f for f in os.listdir(pkg) if f.endswith(".py"))
    missing = [f for f in REQUIRED if not os.path.isfile(os.path.join(pkg, f))]
    left = [f for f in LEFTOVERS if os.path.isfile(os.path.join(pkg, f))]
    R.check("S01.required_files", not missing, f"必須ファイルが揃っている({len(files)} 個の .py)", f"足りないファイル: {missing}")
    R.check("S01.v01_leftovers", not left, "v0.1 の遺物(mmd_bridge.py / convert.py)は無い", f"v0.1 の遺物が残っている: {left}")
    pyc = os.path.isdir(os.path.join(pkg, "__pycache__"))
    R.check("S01.no_pycache", not pyc, "__pycache__ は無い", "__pycache__ が残っている(配布物に入れない。run_tests_v2.sh が最後に消す)", level="WARN")
    junk = [f for f in os.listdir(pkg) if f.endswith((".pyc", ".orig", ".rej", ".swp", ".DS_Store", ".blend1"))]
    R.check("S01.no_junk", not junk, "ゴミファイルは無い", f"ゴミファイル: {junk}", level="WARN")

    all_src = {}
    syntax39, syntax_new, mmd_hits, removed, devpaths, fnest = [], [], [], [], [], []
    for f in files:
        path = os.path.join(pkg, f)
        try:
            src = open(path, encoding="utf-8").read()
        except UnicodeDecodeError:
            R.add("S03.utf8", "FAIL", f"{f}: UTF-8 で読めない")
            continue
        all_src[f] = src
        try:
            tree = ast.parse(src, filename=f, feature_version=(3, 11))
        except SyntaxError as exc:
            syntax_new.append(f"{f}:{exc.lineno} {exc.msg}")
            continue
        for ln, what in mmd_refs(tree):
            mmd_hits.append(f"{f}:{ln} {what}")
        code = strip_comments_and_docstrings(src)
        lines = src.splitlines()
        for pat, why in REMOVED_API:
            if not re.search(pat, code):
                continue
            # hasattr / バージョン分岐で守られていれば問題なし(直前 10 行以内に hasattr か bpy.app.version がある)
            guarded = True
            for i, ln in enumerate(lines):
                if re.search(pat, ln) and not ln.strip().startswith("#"):
                    ctx = "\n".join(lines[max(0, i - 10):i + 1])
                    if "hasattr" not in ctx and "bpy.app.version" not in ctx and "getattr" not in ctx:
                        guarded = False
                        break
            if not guarded:
                removed.append(f"{f}: {why}")
        for pat in DEV_PATHS:
            for m in re.finditer(pat, code):
                devpaths.append(f"{f}: {pat}")
                break
        nh = fstring_nested_quote_hits(src)
        if nh:
            fnest.append(f"{f}:{nh[:3]}")
    R.check("S02.no_mmd_tools", not mmd_hits, "mmd_tools / opencc を import・参照していない", "MMD Tools に触れている: " + "; ".join(mmd_hits[:6]))
    R.check("S03.syntax_311", not syntax_new, "Python 3.11 の構文で解釈できる", "3.11 で解釈できない書き方: " + "; ".join(syntax_new[:4]))
    if fnest:
        R.add("S03.fstring_312", "FAIL", "f文字列の中で同じ引用符を使っている(Python 3.12 以降でしか動かない。Blender 4.2 は 3.11): " + "; ".join(fnest[:4]))
    else:
        R.add("S03.fstring_312", "PASS" if sys.version_info >= (3, 12) else "SKIP", "f文字列に 3.12 専用の書き方は無い")
    # 実際に Python 3.9 でコンパイルしてみる(3.9 で通れば 3.11 でも構文は通る)
    py39 = "/usr/bin/python3"
    if os.path.exists(py39):
        bad = []
        for f in files:
            r = subprocess.run([py39, "-c", "import sys,ast; ast.parse(open(sys.argv[1], encoding='utf-8').read())", os.path.join(pkg, f)], capture_output=True, text=True)
            if r.returncode != 0:
                bad.append(f"{f}: {r.stderr.strip().splitlines()[-1][:100] if r.stderr.strip() else '?'}")
        if bad:
            R.add("S03.compile_py39", "WARN", "Python 3.9 では構文エラー(3.10 以降の match 文などを使っている。Blender 4.2=3.11 なら問題ないが確認): " + "; ".join(bad[:4]))
        else:
            R.add("S03.compile_py39", "PASS", "Python 3.9 の構文で全ファイルが通る")
    R.check("S04.removed_api", not removed, "消えた/名前が変わった API を使っていない", "4.2 と 5.x で挙動が割れる API: " + "; ".join(sorted(set(removed))[:5]), level="WARN")
    R.check("S05.no_dev_paths", not devpaths, "開発環境の絶対パスの埋め込みは無い", "開発環境のパスが埋め込まれている: " + "; ".join(sorted(set(devpaths))[:5]))
    jp_hits, i18n_missing = i18n_scan(pkg)
    R.check("S10.english_default", not jp_hits, "利用者向けの文章は英語(日本語の文字列リテラルは i18n_ja.py だけ)",
            f"日本語の文字列リテラルが残っている({len(jp_hits)} 個): " + ", ".join(jp_hits[:12]))
    R.check("S11.i18n_keys", not i18n_missing, "T() と画面の英語は全部 i18n_ja.py の辞書にある(日本語 Blender で訳が出る)",
            f"辞書に無い英語({len(i18n_missing)} 個): " + "; ".join(i18n_missing[:8]))

    # ランチャー: 旧 tools/ は「ドラッグ＆ドロップ版/」に置き換えた(.bat/.command の点検は check_launchers.py)。パッケージの中に旧版を残さない
    R.check("S08.no_old_tools", not os.path.exists(os.path.join(pkg, "tools")), "パッケージの中に旧ランチャー(tools/)が残っていない(ドラッグ＆ドロップ版/ に移した)",
            "tools/ が残っている(旧ランチャー。ドラッグ＆ドロップ版/ に移したので消す)")

    # バージョン
    vers = {}
    mpath = os.path.join(pkg, "blender_manifest.toml")
    manifest = None
    if os.path.isfile(mpath):
        try:
            import tomllib
            with open(mpath, "rb") as f:
                manifest = tomllib.load(f)
            vers["manifest"] = manifest.get("version")
        except Exception as exc:  # noqa: BLE001
            R.add("S07.manifest_parse", "FAIL", f"blender_manifest.toml を読めない: {exc}")
    opt = all_src.get("options.py", "")
    m = re.search(r'VERSION\s*=\s*"([^"]+)"', opt)
    if m:
        vers["options.VERSION"] = m.group(1)
    init = all_src.get("__init__.py", "")
    m = re.search(r'"version"\s*:\s*\((\d+)\s*,\s*(\d+)\s*,\s*(\d+)\)', init)
    if m:
        vers["bl_info"] = ".".join(m.groups())
    bad = {k: v for k, v in vers.items() if v != a.version}
    R.check("S06.versions", vers and not bad, f"バージョンが {a.version} でそろっている {vers}", f"バージョンが {a.version} になっていない: {bad}(全体 {vers})")

    # 拡張機能
    if manifest is not None:
        need = ["schema_version", "id", "version", "name", "tagline", "maintainer", "type", "blender_version_min", "license"]
        miss = [k for k in need if k not in manifest]
        probs = []
        if manifest.get("id") != "stage2pmx":
            probs.append(f"id が stage2pmx ではない: {manifest.get('id')!r}")
        if manifest.get("type") != "add-on":
            probs.append("type が add-on ではない")
        bvm = str(manifest.get("blender_version_min", ""))
        try:
            if tuple(int(x) for x in bvm.split(".")[:2]) > (4, 2):
                probs.append(f"blender_version_min={bvm}(4.2 を対象にするなら 4.2.0 以下)")
        except ValueError:
            probs.append(f"blender_version_min が読めない: {bvm!r}")
        if "wheels" in manifest:
            probs.append("wheels を使っている(外部パッケージに依存してはいけない)")
        perms = manifest.get("permissions", {})
        if "network" in perms:
            probs.append("network 権限を要求している(ダウンロードはしないはず)")
        R.check("S07.manifest_fields", not miss and not probs, "blender_manifest.toml: 必須項目あり・id/type/最小バージョンが適切", f"blender_manifest.toml の問題: 足りない={miss} {probs}")
    try:
        import bpy
        r = subprocess.run([bpy.app.binary_path, "--command", "extension", "validate", pkg], capture_output=True, text=True, timeout=120)
        out = (r.stdout + r.stderr).strip()
        ok = r.returncode == 0 and "error" not in out.lower().replace("no error", "")
        R.check("S07.extension_validate", ok, "blender --command extension validate: 問題なし", f"extension validate が問題を報告: {out[-300:]}")
    except Exception as exc:  # noqa: BLE001
        R.add("S07.extension_validate", "SKIP", f"extension validate を実行できなかった: {exc}")

    R.print_report(show=("FAIL", "WARN", "PASS"))
    if a.grade:
        R.save(a.grade, pkg=pkg)
    s = R.summary()
    print(f"[static_checks] PASS={s['PASS']} FAIL={s['FAIL']} WARN={s['WARN']} SKIP={s['SKIP']}")
    return 1 if s["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
