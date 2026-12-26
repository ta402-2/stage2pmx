# -*- coding: utf-8 -*-
"""
check_launchers.py  --  「ドラッグ＆ドロップ版」(PMX変換.bat / PMX変換.command)の点検

    blender -b --factory-startup -P tests/check_launchers.py -- \
        --dd-dir <ドラッグ＆ドロップ版> --ref-pkg <stage2pmx> --work <作業フォルダ> \
        --blend <test_stage.blend> --textures <test_stage/textures> --blender <Blender の実行ファイル> \
        --poison <毒入り mmd_tools の置き場> --grade <結果JSON>

点検すること:
  L01 中身      PMX変換.bat / PMX変換.command / stage2pmx / はじめに読んでね.txt があり、余計なもの(__pycache__ など)が無い
  L02 コピー    同梱の stage2pmx が、本体(stage2pmx/)と1バイトも違わない(古いコピーを配ってしまわない)
  L03 .command  shebang・LF・実行権限・zsh の構文・危ない命令(eval, rm)が無い
  L04 .bat      Mac では動かせないので、構造を点検する(Windows 11 の日本語ロケールで実際に動かして決めた形):
                CRLF のみ・BOM 無し・Shift_JIS(cp932)で保存(UTF-8 ではない)・chcp 932 までと chcp 65001 から後ろは
                ASCII だけ・Shift_JIS の2バイト目が | ^ になる文字が無い・ラベル/goto/call が無い
                (日本語版 Windows の cmd は、UTF-8 の .bat を chcp 65001 で読むと日本語の行の長さを数え違えて、
                行の途中を命令として実行する。ラベルを探すときも同じように読み違えるので、使わない設計)・
                ( ) ブロックの対応と、echo 本文の特殊文字(ブロックを壊す ) & | < > ^)・rem 行の %・
                Blender を探す順番・引数の引用符・--factory-startup など・ERRORLEVEL の読み方・遅延展開が無効・
                del/rd が一時の要約ファイルだけ・ファイル名の一覧 %* をブロックや for の中で使わない
                (半角の括弧を含むファイル名で文法エラーになるため。1ファイルずつの処理は batch.py が行う)
  L05 実行      .command を、空白・日本語・括弧を含む場所の .blend で本当に動かす(Blender 実機):
                A 複数(成功2・壊れた .blend・.blend1・.txt・存在しない)→ 成功2/失敗4・終了コード1・.blend は不変
                  出力の PMX が pmx_reader.validate を通り、report.json の数と一致し、cli.py を直接動かした結果と PMX・画像が同一
                B 引数なし(入力なし)→ 終了コード2 / C 環境変数 BLENDER_EXE が違う → 2 / D 設定行 BLENDER_SETTING が違う → 2
                E 設定行 EXTRA_OPTIONS と、.app の場所指定(BLENDER_EXE=…/Blender.app)→ オプションが効く
                F 端末(pty)に .blend をドラッグしたときの入力(バックスラッシュ付きの空白)→ 変換できる・最後の Enter 待ち
                全て「毒入り」mmd_tools を置いた状態で動かす(MMD Tools に触れたら失敗する)
  L06 batch.py  .bat が呼ぶ本体を、.bat と同じ引数の形で動かす(Blender 実機):
                半角括弧(空白なし)・空白と全角・区切り文字(, ; =)の名前の .blend と .blend1・存在しないファイル
                → 成功3/失敗2・終了コード1、オプションの受け渡し、全部成功で0、ファイル無しで2
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True      # __pycache__ を残さない
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_testlib as TL  # noqa: E402

EXPECTED_ENTRIES = {"PMX変換.bat", "PMX変換.command", "stage2pmx", "はじめに読んでね.txt"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree(root):
    """{相対パス: sha256}。__pycache__ は除く"""
    out = {}
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            if f.endswith(".pyc") or f == ".DS_Store":
                continue
            p = os.path.join(base, f)
            out[os.path.relpath(p, root)] = sha256(p)
    return out


# ---------------------------------------------------------------------------
# .bat の構造点検(Mac では動かせないので、壊れやすい所を機械的に見る。点検の形は Windows 11 の実機で決めた)
# ---------------------------------------------------------------------------

def lint_bat(data):
    """(問題のリスト) を返す。data は .bat のバイト列"""
    probs = []
    if data.startswith(b"\xef\xbb\xbf"):
        probs.append("BOM が付いている(先頭行が壊れる)")
    if data.count(b"\n") != data.count(b"\r\n") or b"\r" in data.replace(b"\r\n", b""):
        probs.append("改行が CRLF だけになっていない(LF だけの行があると ( ) ブロックが誤動作することがある)")
    # 文字コード: Shift_JIS(cp932)。日本語版 Windows の cmd は、UTF-8 の .bat を chcp 65001 で読むと、日本語を含む行の
    # 長さを数え違えて行の途中を命令として実行する(Windows 11 の日本語ロケールで確認。chcp 65001 を先に済ませても同じ)
    if any(b > 127 for b in data):
        try:
            data.decode("utf-8")
            probs.append("UTF-8 で保存されている(日本語版 Windows の cmd が日本語の行を読み違えて、行の途中を命令として実行する。Shift_JIS(cp932)で保存する)")
        except UnicodeDecodeError:
            pass
    try:
        text = data.decode("cp932")
    except UnicodeDecodeError as exc:
        return probs + [f"Shift_JIS(cp932)として読めない: {exc}"]
    lines = text.split("\r\n")
    # chcp 932(ここから日本語を Shift_JIS として読む) → chcp 65001(Blender の出力を UTF-8 で表示。ここから後ろは ASCII だけ)
    def _is_rem(ln):
        low = ln.strip().lower()
        return low == "rem" or low.startswith("rem ") or low.startswith("rem\t")
    i932 = next((i for i, ln in enumerate(lines) if re.match(r"^\s*chcp\s+932\b", ln, re.I)), None)
    i65001 = next((i for i, ln in enumerate(lines) if not _is_rem(ln) and re.search(r"\bchcp\s+65001\b", ln, re.I)), None)
    if i932 is None:
        probs.append("chcp 932 が無い(利用者の窓の文字コードが 932 でないと、日本語の行を読み違える)")
    if i65001 is None:
        probs.append("chcp 65001 が無い(Blender の出力の日本語(ファイルの場所など)が文字化けする)")
    if i932 is not None and i65001 is not None and i932 > i65001:
        probs.append("chcp 932 が chcp 65001 より後ろにある")
    for i, ln in enumerate(lines):
        if not any(ord(c) > 127 for c in ln):
            continue
        if i932 is not None and i <= i932:
            probs.append(f"L{i + 1}: chcp 932 より前に ASCII 以外がある(利用者の窓の文字コードのまま読まれる): {ln.strip()[:40]}")
        if i65001 is not None and i >= i65001:
            probs.append(f"L{i + 1}: chcp 65001 より後ろに ASCII 以外がある(cmd が行の長さを数え違えて、行の途中を命令として実行する): {ln.strip()[:40]}")
        for ch in ln:
            if ord(ch) > 127:
                b = ch.encode("cp932")
                if len(b) == 2 and b[1] in (0x7C, 0x5E):
                    probs.append(f"L{i + 1}: 『{ch}』の Shift_JIS の2バイト目が {chr(b[1])!r}(chcp 932 が効かない環境で、パイプ・エスケープとして解釈される)")
    # ラベル・goto・call
    for no, ln in enumerate(lines, 1):
        s = ln.strip()
        if re.match(r"^:[^:\s]", s):
            probs.append(f"L{no}: ラベルがある({s[:30]}): 日本語の行があるファイルを chcp 65001 で読むと、ラベルを探すときに行を読み違える")
        if re.match(r"^(goto|call)\b", s, re.I) or re.search(r"\b(goto|call)\s+:", s, re.I):
            probs.append(f"L{no}: goto/call がある: {s[:50]}")
    # ( ) の対応、echo 本文、rem 行
    depth = 0
    for no, ln in enumerate(lines, 1):
        s = ln.strip()
        low = s.lower()
        if low == "rem" or low.startswith("rem ") or low.startswith("rem\t"):
            for ch in "%&|<>^":
                if ch in s:
                    probs.append(f"L{no}: rem 行に {ch!r}(コメントでも展開・解釈されることがある): {s[:50]}")
            continue
        depth_before = depth
        ln2 = re.sub(r'^(\s*)>>?"[^"]*"\s+', r"\1", ln)        # 行頭のリダイレクト(>>"file" echo …)を除く
        s2 = ln2.strip()
        is_echo = re.match(r"^(\)\s*else\s+)?echo\b", s2, re.I) is not None
        inq = False
        i = 0
        while i < len(ln2):
            c = ln2[i]
            if c == '"':
                inq = not inq
            elif not inq:
                if c == "^":
                    i += 2
                    continue
                if c == "(" and not is_echo:
                    depth += 1
                elif c == ")":
                    if is_echo:
                        probs.append(f"L{no}: echo の本文に引用符の外の ')'(ブロックを閉じてしまう): {s2[:60]}")
                    else:
                        depth -= 1
                elif is_echo and c in "&|<>":
                    probs.append(f"L{no}: echo の本文に {c!r}: {s2[:60]}")
            i += 1
        if inq:
            probs.append(f"L{no}: 引用符が閉じていない: {s2[:60]}")
        if "%*" in ln2 and not low.startswith("rem"):
            if depth_before > 0 or depth > 0:
                probs.append(f"L{no}: ファイル名の一覧 %* が ( ) ブロックの中にある(半角の括弧を含むファイル名で文法エラー): {s2[:60]}")
            if re.search(r"\bin\s*\([^)]*%\*", ln2, re.I):
                probs.append(f"L{no}: ファイル名の一覧 %* を for の ( ) の中で使っている(半角の括弧・, ; = で壊れる): {s2[:60]}")
        if depth < 0:
            probs.append(f"L{no}: ')' が多い")
            depth = 0
    if depth != 0:
        probs.append(f"( ) の対応が取れていない(depth={depth})")
    # 変数の読み方
    if "%errorlevel%" in text.lower():
        probs.append("%ERRORLEVEL% を使っている(ブロックの中では古い値になる。if errorlevel を使う)")
    if "if errorlevel 1" not in text or "if not errorlevel 0" not in text:
        probs.append("終了コードの判定が if errorlevel 1 / if not errorlevel 0 の両方では無い(異常終了の負の値を見落とす)")
    if "DisableDelayedExpansion" not in text:
        probs.append("遅延展開を無効にしていない(ファイル名に ! があると壊れる)")
    # 引数の引用符(空白・括弧を含むパス)
    for no, ln in enumerate(lines, 1):
        if ln.strip().lower().startswith("rem"):
            continue
        inq = False
        for m in re.finditer(r'"|%%~[a-z]+F|%CLI%|%BATCH%|%BL%|%S2P_SUM%|%BLENDER_SETTING%|%BLENDER_EXE%', ln):
            t = m.group(0)
            if t == '"':
                inq = not inq
            elif not inq:
                probs.append(f"L{no}: パスの変数 {t} が引用符の外にある(空白・括弧を含むパスで壊れる): {ln.strip()[:60]}")
    # 必須の要素
    for needle, why in [
        ("--factory-startup", "ユーザー設定に左右されないための --factory-startup"),
        ("--python-exit-code 1", "失敗を終了コードで返す --python-exit-code 1"),
        ('-P "%BATCH%"', "batch.py を -P で実行"),
        ("stage2pmx\\batch.py", "同梱の stage2pmx\\batch.py を使う"),
        ("--files %*", "ドロップされたファイルをそのまま batch.py に渡す"),
        ("pause", "キーを押すまで閉じない pause"),
        ("exit /b", "終了コードを返す exit /b"),
        ("Blender Foundation\\Blender *", "Program Files の Blender を探す"),
        ("Steam\\steamapps\\common\\Blender\\blender.exe", "Steam の標準の場所"),
        ("where blender.exe", "PATH から探す"),
        ("BLENDER_SETTING", "冒頭の設定行"),
        ("EXTRA_OPTIONS", "オプションの設定行"),
    ]:
        if needle not in text:
            probs.append(f"必要な記述が無い: {why}({needle})")
    # 探す順番: 設定行 → 環境変数 → Program Files → Steam → PATH
    order = []
    for key in ["defined BLENDER_SETTING", "defined BLENDER_EXE", "Blender Foundation\\Blender *", "Steam\\steamapps", "where blender.exe"]:
        j = text.find(key, max(0, text.find("rem ---- Blender を探す")))
        order.append(j)
    if min(order) < 0 or order != sorted(order):
        probs.append(f"Blender を探す順番が 設定行 → 環境変数 → Program Files → Steam → PATH ではない: {order}")
    # 設定行がファイル冒頭にある
    head = "\r\n".join(lines[:30])
    if 'set "BLENDER_SETTING=' not in head:
        probs.append("設定行 BLENDER_SETTING がファイル冒頭(30行以内)に無い")
    # 消す命令は要約の一時ファイルだけ
    for no, ln in enumerate(lines, 1):
        s = ln.strip()
        if s.lower().startswith("rem"):
            continue
        if re.search(r"\b(del|erase|rd|rmdir|format|move|xcopy|robocopy|reg|net|sc|taskkill|powershell)\b", s, re.I):
            if not re.match(r'^del\s+"%S2P_SUM%"\s+>nul\s+2>&1$', s, re.I):
                probs.append(f"L{no}: 消す/書き換える/外部の命令がある: {s[:60]}")
    return probs


def swap_lines(data, key_a, key_b):
    """key_a を含む(最初の)行と key_b を含む(最初の)行を入れ替えた複製(壊し方の用意)"""
    lines = data.split(b"\r\n")
    ia = next(i for i, ln in enumerate(lines) if key_a in ln and not ln.lstrip().lower().startswith(b"rem"))
    ib = next(i for i, ln in enumerate(lines) if key_b in ln and not ln.lstrip().lower().startswith(b"rem"))
    lines[ia], lines[ib] = lines[ib], lines[ia]
    return b"\r\n".join(lines)


def lint_command(path):
    probs = []
    data = open(path, "rb").read()
    if not data.startswith(b"#!/bin/zsh"):
        probs.append("1行目が #!/bin/zsh ではない")
    if b"\r" in data:
        probs.append("CR(Windows の改行)が混じっている(zsh で動かない)")
    if not os.access(path, os.X_OK):
        probs.append("実行権限が無い(chmod +x)")
    if data.startswith(b"\xef\xbb\xbf"):
        probs.append("BOM が付いている")
    text = data.decode("utf-8", "replace")
    for pat, why in [(r"(^|[^\w$])eval\b", "eval を使っている"), (r"\brm\s", "rm を呼んでいる"), (r"\bsudo\b", "sudo を呼んでいる"),
                     (r"\bcurl\b|\bwget\b|\bpip\b", "ネットワーク・インストールの命令がある")]:
        code = "\n".join(ln for ln in text.split("\n") if not ln.lstrip().startswith("#"))
        if re.search(pat, code):
            probs.append(why)
    if shutil.which("zsh"):        # Windows には zsh が無い(そのときは main で SKIP と記録する)
        r = subprocess.run(["zsh", "-n", path], capture_output=True, text=True)
        if r.returncode != 0:
            probs.append("zsh -n の構文エラー: " + (r.stderr or r.stdout).strip()[:200])
    for needle in ["--factory-startup", "--python-exit-code 1", "cli.py", "BLENDER_SETTING", "EXTRA_OPTIONS", "/Applications/Blender.app"]:
        if needle not in text:
            probs.append(f"必要な記述が無い: {needle}")
    return probs


# ---------------------------------------------------------------------------
# 実行
# ---------------------------------------------------------------------------

def run(cmd, env_extra=None, stdin=None, cwd=None, timeout=600, drop=()):
    env = dict(os.environ)
    for k in drop:
        env.pop(k, None)
    env["S2P_NO_PAUSE"] = "1"
    env.update(env_extra or {})
    r = subprocess.run(cmd, stdin=(subprocess.DEVNULL if stdin is None else None), input=stdin, capture_output=True,
                       cwd=cwd, env=env, timeout=timeout)
    return r.returncode, r.stdout.decode("utf-8", "replace") + r.stderr.decode("utf-8", "replace")


def load_pmx_reader(pkg):
    import importlib.util
    if "stage2pmx" not in sys.modules or not hasattr(sys.modules["stage2pmx"], "__path__"):
        spec = importlib.util.spec_from_file_location("stage2pmx", os.path.join(pkg, "__init__.py"), submodule_search_locations=[pkg])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["stage2pmx"] = mod
        spec.loader.exec_module(mod)
    from stage2pmx import pmx_reader
    return pmx_reader


def run_in_pty(cmd, env, cwd, script, timeout=600):
    """本物の端末(pty)でコマンドを動かし、script=[(待つ文字列, 送る文字列), …] の順に、案内が出てから入力する。(出力, 終了コード)"""
    import pty
    import select
    import time
    master, slave = pty.openpty()
    proc = subprocess.Popen(cmd, stdin=slave, stdout=slave, stderr=slave, cwd=cwd, env=env, close_fds=True, start_new_session=True)
    os.close(slave)
    buf = b""
    step = 0
    t0 = time.time()
    try:
        while time.time() - t0 < timeout:
            r, _, _ = select.select([master], [], [], 0.5)
            if r:
                try:
                    chunk = os.read(master, 65536)
                except OSError:
                    chunk = b""
                if not chunk:
                    break
                buf += chunk
            if step < len(script) and script[step][0].encode("utf-8") in buf:
                time.sleep(0.3)
                os.write(master, script[step][1].encode("utf-8"))
                step += 1
            if proc.poll() is not None and not r:
                break
        else:
            proc.kill()
        proc.wait(timeout=30)
    finally:
        os.close(master)
    return buf.decode("utf-8", "replace"), proc.returncode


def summary_section(out):
    """出力の「結果:」より後ろ(最後のまとめ)"""
    i = out.rfind("結果: 成功")
    return out[i:] if i >= 0 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dd-dir", required=True)
    ap.add_argument("--ref-pkg", required=True, help="本体のパッケージ(stage2pmx/)。同梱コピーとの一致を見る")
    ap.add_argument("--work", required=True)
    ap.add_argument("--blend", required=True)
    ap.add_argument("--textures", required=True)
    ap.add_argument("--blender", required=True)
    ap.add_argument("--poison", default=None)
    ap.add_argument("--grade", default=None)
    ap.add_argument("--no-run", action="store_true", help="構造の点検だけ(Blender を動かさない)")
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    R = TL.Results("check_launchers")

    dd = os.path.abspath(a.dd_dir)
    # ---- L01 中身 ----
    entries = set(os.listdir(dd)) if os.path.isdir(dd) else set()
    R.check("L01.expected_entries", EXPECTED_ENTRIES <= entries, "PMX変換.bat / PMX変換.command / stage2pmx / はじめに読んでね.txt がそろっている",
            f"足りないもの: {sorted(EXPECTED_ENTRIES - entries)}")
    extra = sorted(entries - EXPECTED_ENTRIES)
    junk = [e for e in extra if e in ("__pycache__", ".DS_Store") or e.endswith((".pyc", ".blend1", ".tmp"))]
    R.check("L01.no_junk", not junk, "ゴミ(__pycache__ など)が無い", f"ゴミが残っている: {junk}")
    R.check("L01.no_extra", not (set(extra) - set(junk)), "余計なファイルが無い", f"想定外のファイル: {sorted(set(extra) - set(junk))}", level="WARN")
    pk = os.path.join(dd, "stage2pmx")
    pyc = [os.path.relpath(os.path.join(b, d), dd) for b, ds, _ in os.walk(pk) for d in ds if d == "__pycache__"] if os.path.isdir(pk) else []
    R.check("L01.no_pycache_in_pkg", not pyc, "同梱の stage2pmx に __pycache__ が無い", f"__pycache__ が残っている: {pyc}")

    # ---- L02 同梱コピーが本体と同じ ----
    if os.path.isdir(pk) and os.path.isdir(a.ref_pkg):
        t1, t2 = tree(pk), tree(a.ref_pkg)
        only_dd = sorted(set(t1) - set(t2))
        only_ref = sorted(set(t2) - set(t1))
        diff = sorted(k for k in set(t1) & set(t2) if t1[k] != t2[k])
        R.check("L02.pkg_copy_identical", not (only_dd or only_ref or diff), f"同梱の stage2pmx は本体と同一({len(t1)} ファイル)",
                f"本体と違う: 同梱にだけ={only_dd[:5]} 本体にだけ={only_ref[:5]} 内容が違う={diff[:5]}")
        left = [k for k in t1 if k.startswith("tools" + os.sep)]
        R.check("L02.no_old_tools", not left, "旧ランチャー(tools/)は残っていない", f"tools/ が残っている: {left[:3]}")
    else:
        R.add("L02.pkg_copy_identical", "FAIL", "同梱の stage2pmx か本体が見つからない")

    # ---- L03 .command ----
    cmd_path = os.path.join(dd, "PMX変換.command")
    if os.path.isfile(cmd_path):
        pr = lint_command(cmd_path)
        R.check("L03.command_static", not pr, "PMX変換.command: shebang・LF・実行権限・zsh 構文・危ない命令なし", "PMX変換.command の問題: " + "; ".join(pr))
        if not shutil.which("zsh"):
            R.add("L03.command_zsh_syntax", "SKIP", "zsh が無い環境(Windows など)なので、PMX変換.command の構文検査(zsh -n)は省略")
    else:
        R.add("L03.command_static", "FAIL", "PMX変換.command が無い")

    # ---- L04 .bat ----
    bat_path = os.path.join(dd, "PMX変換.bat")
    if os.path.isfile(bat_path):
        pr = lint_bat(open(bat_path, "rb").read())
        R.check("L04.bat_static", not pr, "PMX変換.bat: CRLF・BOM無し・Shift_JIS・chcp 932 まで/chcp 65001 から後ろは ASCII・ラベル無し・( ) の対応・引用符・探す順番・終了コード", "PMX変換.bat の問題: " + " | ".join(pr[:8]))
        # 点検の点検: 壊したバッチを、点検がちゃんと弾くか
        good = open(bat_path, "rb").read()
        mutants = {
            "LF だけ": good.replace(b"\r\n", b"\n"),
            "BOM": b"\xef\xbb\xbf" + good,
            "UTF-8 で保存": good.decode("cp932").encode("utf-8"),
            "chcp 932 より前に日本語": "rem 日本語\r\n".encode("cp932") + good,
            "chcp 932 が無い": re.sub(rb"(?m)^chcp 932[^\r\n]*\r\n", b"", good, count=1),
            "chcp 65001 より後ろに日本語": good.replace(b"\r\npause\r\n", "\r\necho 日本語\r\npause\r\n".encode("cp932"), 1),
            "2バイト目が | の文字": good.replace("echo ダブルクリックだけでは動きません。".encode("cp932"), "echo ダブルクリックだけでは動きません。ポップアップ".encode("cp932"), 1),
            "ラベル": good + b"\r\n:done\r\n",
            "goto": good + b"\r\ngoto done\r\n",
            "引用符なしのパス": good.replace(b'-P "%BATCH%"', b"-P %BATCH%"),
            "%ERRORLEVEL%": good.replace(b"if errorlevel 1 set", b"if %ERRORLEVEL% GEQ 1 set"),
            "遅延展開": good.replace(b"DisableDelayedExpansion", b"EnableDelayedExpansion"),
            "echo の ) ": good.replace("echo ダブルクリックだけでは動きません。".encode("cp932"), "echo ダブルクリックだけでは動きません(注意)。".encode("cp932")),
            "括弧が足りない": good.replace("  set \"S2P_RC=2\"\r\n)\r\n\r\nrem ---- 変換".encode("cp932"), "  set \"S2P_RC=2\"\r\n\r\nrem ---- 変換".encode("cp932"), 1),
            "for で %*": good + b"\r\nfor %%F in (%*) do echo %%F\r\n",
            "ブロックの中の %*": good.replace(b'if "%S2P_RC%"=="0" "%BL%"', b'if "%S2P_RC%"=="0" (\r\n  "%BL%"', 1).replace(b"--files %*\r\n", b"--files %*\r\n)\r\n", 1),
            "pause 無し": good.replace(b"\r\npause\r\n", b"\r\n"),
            "--factory-startup 無し": good.replace(b"--factory-startup ", b""),
            "探す順番": swap_lines(good, b"Steam\\steamapps", b"where blender.exe"),
        }
        missed = []
        for name, data in mutants.items():
            if data == good:
                missed.append(name + "(壊せていない)")
                continue
            if not lint_bat(data):
                missed.append(name)
        R.check("L04.bat_lint_detects", not missed, f"バッチの点検は、壊した {len(mutants)} 通りを全部弾く", f"点検が見逃した壊し方: {missed}")
    else:
        R.add("L04.bat_static", "FAIL", "PMX変換.bat が無い")

    # ---- L05 実行 ----
    if a.no_run:
        R.print_report(show=("FAIL", "WARN", "PASS"))
        if a.grade:
            R.save(a.grade)
        return 1 if R.summary()["FAIL"] else 0

    work = os.path.abspath(a.work)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    # 配布フォルダのコピー(空白・日本語・括弧を含む場所)。本体の dd には __pycache__ を作らせない
    ddc = os.path.join(work, "配布 フォルダ (コピー)")
    shutil.copytree(dd, ddc, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    launcher = os.path.join(ddc, "PMX変換.command")
    envx = {}
    # cli.py を直接動かすときは、本体の child_env と同じ環境(パッケージの親を PYTHONPATH に。--python-use-system-env と組)
    envx["PYTHONPATH"] = os.path.dirname(os.path.abspath(a.ref_pkg))
    envx["PYTHONNOUSERSITE"] = "1"
    envx["PYTHONDONTWRITEBYTECODE"] = "1"
    if a.poison:
        envx["BLENDER_USER_SCRIPTS"] = a.poison
    default_app = "/Applications/Blender.app/Contents/MacOS/Blender"
    if os.path.abspath(a.blender) != default_app or not os.path.exists(default_app):
        envx["BLENDER_EXE"] = a.blender               # 標準の場所に無いときだけ環境変数で教える

    IN = os.path.join(work, "入力 フォルダ")
    os.makedirs(IN)
    good1 = os.path.join(IN, "ス テージ.blend")
    good2 = os.path.join(IN, "二つ目 (2).blend")
    shutil.copy(a.blend, good1)
    shutil.copy(a.blend, good2)
    shutil.copytree(a.textures, os.path.join(IN, "textures"))
    bad = os.path.join(IN, "壊れ.blend")
    open(bad, "w").write("not a blend file")
    bak = os.path.join(IN, "ス テージ.blend1")
    open(bak, "w").write("x")
    memo = os.path.join(IN, "メモ.txt")
    open(memo, "w").write("m")
    missing = os.path.join(IN, "無い.blend")
    sha_before = {p: sha256(p) for p in (good1, good2)}

    # A: 複数・成功と失敗が混ざる
    rc, out = run([launcher, good1, good2, bad, bak, memo, missing], env_extra=envx, cwd=work)
    open(os.path.join(work, "A.log"), "w", encoding="utf-8").write(out)
    R.check("L05.A.exit_code", rc == 1, "混在(成功2・失敗4)→ 終了コード 1", f"終了コード {rc}(1 のはず)")
    tail = summary_section(out)
    R.check("L05.A.summary_counts", "成功 2 件 / 失敗 4 件" in tail, "最後のまとめに『成功 2 件 / 失敗 4 件』", "まとめの件数が違う: " + tail[:120].replace("\n", " "))
    for key, why in [("ファイルが見つかりません", "存在しないファイル"), (".blend ファイルではありません", ".blend1/.txt"), ("変換に失敗しました", "壊れた .blend")]:
        n = tail.count(key)
        want = 2 if "ではありません" in key else 1
        R.check(f"L05.A.reason.{why}", n == want, f"『{key}』が {want} 回(まとめ)", f"『{key}』が {n} 回(期待 {want})")
    R.check("L05.A.ok_lines", tail.count("OK  ") == 2 and tail.count("NG  ") == 4, "OK が2行・NG が4行", f"OK={tail.count('OK  ')} NG={tail.count('NG  ')}")
    R.check("L05.A.banner_note", "英語の WARNING や ERROR" in out, "『英語の WARNING や ERROR は Blender の内部ログ』の案内が出る", "案内が出ていない")
    R.check("L05.A.blend_unchanged", all(sha256(p) == h for p, h in sha_before.items()), "元の .blend は不変", "元の .blend が書き換えられた")

    pr = None
    for blend in (good1, good2):
        stem = os.path.splitext(os.path.basename(blend))[0]
        outd = os.path.join(IN, stem + "_PMX")
        pmx = os.path.join(outd, stem + ".pmx")
        rj = os.path.join(outd, "report.json")
        tag = "L05.A." + ("1" if blend == good1 else "2")
        ok = os.path.isfile(pmx) and os.path.isfile(rj) and os.path.isdir(os.path.join(outd, "textures")) and os.path.isfile(os.path.join(outd, "変換レポート.txt"))
        R.check(tag + ".outputs", ok, f"{stem}_PMX に PMX・textures・変換レポート.txt・report.json ができた", f"{outd} に出力が足りない: {os.listdir(outd) if os.path.isdir(outd) else '(フォルダ無し)'}")
        if not ok:
            continue
        rep = json.load(open(rj, encoding="utf-8"))
        R.check(tag + ".report_ok", rep.get("ok") is True and rep.get("mode") == "convert", "report.json: ok=True / mode=convert", f"report.json が成功になっていない: ok={rep.get('ok')}")
        R.check(tag + ".out_dir_default", os.path.realpath(rep.get("out_dir", "")) == os.path.realpath(outd), "出力先は .blend の隣の「<名前>_PMX」", f"出力先が違う: {rep.get('out_dir')}")
        if blend == good1:
            R.check(tag + ".previews", all(os.path.isfile(os.path.join(outd, f)) for f in ("プレビュー_変換前.png", "プレビュー_変換後.png", "プレビュー_比較.png")),
                    "プレビュー画像3枚ができた(既定オン)", "プレビュー画像が足りない")
        try:
            pr = pr or load_pmx_reader(a.ref_pkg)
            probs = pr.validate(pmx, stage2pmx=True, check_textures=True)
            R.check(tag + ".pmx_valid", not probs, "pmx_reader.validate(厳密な検査)を通る", "PMX の検査で問題: " + "; ".join(map(str, probs[:3])))
            m = pr.load(pmx)
            c = rep["counts"]
            same = (m.vertex_count() == c["vertices"] and m.face_count() == c["faces"] and len(m.materials) == c["materials"]
                    and len(m.bones) == c["bones"] and len(m.morphs) == c["morphs"] and len(m.textures) == c["textures"])
            R.check(tag + ".counts_match", same, f"PMX を読み直した数が report.json と一致(頂点 {c['vertices']}・材質 {c['materials']}・ボーン {c['bones']})",
                    f"PMX の数と report.json が違う: 頂点{m.vertex_count()}/{c['vertices']} 面{m.face_count()}/{c['faces']} 材質{len(m.materials)}/{c['materials']}")
        except Exception as exc:  # noqa: BLE001
            R.add(tag + ".pmx_valid", "FAIL", f"PMX を読めなかった: {type(exc).__name__}: {exc}")

    # cli.py を直接動かした結果と、PMX・画像が同一(ランチャーが余計な事をしていない)
    direct = os.path.join(work, "direct")
    shutil.copy(a.blend, os.path.join(work, "ス テージ.blend"))
    shutil.copytree(a.textures, os.path.join(work, "textures"))
    rc2, out2 = run([a.blender, "-b", os.path.join(work, "ス テージ.blend"), "--factory-startup", "--python-use-system-env", "--python-exit-code", "1", "-P",
                     os.path.join(a.ref_pkg, "cli.py"), "--", "--out", direct, "--no-preview"], env_extra=envx, cwd=work)
    p1 = os.path.join(IN, "ス テージ_PMX", "ス テージ.pmx")
    p2 = os.path.join(direct, "ス テージ.pmx")
    if rc2 == 0 and os.path.isfile(p1) and os.path.isfile(p2):
        R.check("L05.A.same_as_direct_cli", sha256(p1) == sha256(p2), "ランチャーの PMX は cli.py を直接動かした PMX と1バイトも違わない", "ランチャーの PMX が直接 cli の結果と違う")
        t1, t2 = tree(os.path.join(IN, "ス テージ_PMX", "textures")), tree(os.path.join(direct, "textures"))
        R.check("L05.A.same_textures", t1 == t2, f"textures も同一({len(t1)} 枚)", f"textures が違う: {sorted(set(t1) ^ set(t2))[:3]} {[k for k in t1 if k in t2 and t1[k] != t2[k]][:3]}")
    else:
        R.add("L05.A.same_as_direct_cli", "FAIL", f"直接の cli.py が動かなかった(rc={rc2}): {out2[-200:]}")

    # B: 入力なし
    rc, out = run([launcher], env_extra=envx, cwd=work)
    R.check("L05.B.no_args", rc == 2 and "指定されていません" in out, "引数なし・入力なし → 終了コード 2 と案内", f"rc={rc} out={out[-120:]!r}")

    # C: 環境変数 BLENDER_EXE が違う
    envc = dict(envx, BLENDER_EXE="/nonexistent/Blender")
    rc, out = run([launcher, good1], env_extra=envc, cwd=work)
    R.check("L05.C.bad_env", rc == 2 and "BLENDER_EXE" in out and "ありません" in out, "BLENDER_EXE が違う → 終了コード 2 と案内", f"rc={rc} out={out[-160:]!r}")

    # D: 設定行 BLENDER_SETTING が違う(コピーの先頭の設定行を書き換える)
    ddv = os.path.join(work, "配布 設定違い")
    shutil.copytree(ddc, ddv, ignore=shutil.ignore_patterns("__pycache__"))
    txt = open(os.path.join(ddv, "PMX変換.command"), encoding="utf-8").read()
    assert 'BLENDER_SETTING=""' in txt
    open(os.path.join(ddv, "PMX変換.command"), "w", encoding="utf-8").write(txt.replace('BLENDER_SETTING=""', 'BLENDER_SETTING="/no/such/Blender"', 1))
    rc, out = run([os.path.join(ddv, "PMX変換.command"), good1], env_extra=envx, cwd=work)
    R.check("L05.D.bad_setting", rc == 2 and "BLENDER_SETTING" in out, "設定行 BLENDER_SETTING が違う → 終了コード 2 と案内", f"rc={rc} out={out[-160:]!r}")

    # E: 設定行 EXTRA_OPTIONS と、.app の場所指定
    dde = os.path.join(work, "配布 オプション")
    shutil.copytree(ddc, dde, ignore=shutil.ignore_patterns("__pycache__"))
    txt = open(os.path.join(dde, "PMX変換.command"), encoding="utf-8").read()
    assert 'EXTRA_OPTIONS=""' in txt
    open(os.path.join(dde, "PMX変換.command"), "w", encoding="utf-8").write(txt.replace('EXTRA_OPTIONS=""', 'EXTRA_OPTIONS="--no-preview --bake-size 256"', 1))
    ine = os.path.join(work, "入力 オプション")
    os.makedirs(ine)
    shutil.copy(a.blend, os.path.join(ine, "opt.blend"))
    shutil.copytree(a.textures, os.path.join(ine, "textures"))
    app = a.blender.split(".app/Contents/MacOS/")[0] + ".app" if ".app/Contents/MacOS/" in a.blender else None
    enve = dict(envx)
    if app:
        enve["BLENDER_EXE"] = app                      # .app そのものの指定でも動く
    rc, out = run([os.path.join(dde, "PMX変換.command"), os.path.join(ine, "opt.blend")], env_extra=enve, cwd=work)
    rjp = os.path.join(ine, "opt_PMX", "report.json")
    rep = json.load(open(rjp, encoding="utf-8")) if os.path.isfile(rjp) else {}
    R.check("L05.E.options", rc == 0 and rep.get("options", {}).get("bake_size") == 256 and not os.path.isfile(os.path.join(ine, "opt_PMX", "プレビュー_変換後.png")),
            "EXTRA_OPTIONS(--no-preview --bake-size 256)が効く" + ("・.app の場所指定でも動く" if app else ""),
            f"オプションが効いていない: rc={rc} options={rep.get('options')} out={out[-120:]!r}")

    # F: 端末(pty)に .blend をドラッグした入力(本物の人と同じく、案内が出てから入力する)
    if sys.platform == "darwin" or sys.platform.startswith("linux"):
        inf = os.path.join(work, "入力 端末 (ドラッグ)")
        os.makedirs(inf)
        shutil.copy(a.blend, os.path.join(inf, "ス テージ F.blend"))
        shutil.copytree(a.textures, os.path.join(inf, "textures"))
        dragged = os.path.join(inf, "ス テージ F.blend").replace(" ", "\\ ").replace("(", "\\(").replace(")", "\\)") + " \n"
        envf = dict(os.environ)
        envf.pop("S2P_NO_PAUSE", None)
        envf.update(envx)
        envf["TERM"] = "xterm"
        try:
            outf, rcf = run_in_pty([launcher], envf, work, [("ドラッグ＆ドロップして、Enter キーを押してください", dragged), ("Enter キーを押すと終わります", "\n")], timeout=600)
            okf = os.path.isfile(os.path.join(inf, "ス テージ F_PMX", "ス テージ F.pmx"))
            R.check("L05.F.pty_drag_input", okf and rcf == 0 and "成功 1 件" in outf and "Enter キーを押すと終わります" in outf,
                    "端末に .blend をドラッグした入力(バックスラッシュ付き)で変換でき、最後に Enter 待ちになる", f"端末入力の変換に失敗(rc={rcf}): out={outf[-300:]!r}")
        except Exception as exc:  # noqa: BLE001
            R.add("L05.F.pty_drag_input", "FAIL", f"{type(exc).__name__}: {exc}")
    else:
        R.add("L05.F.pty_drag_input", "SKIP", "pty が使えない OS")

    # ---- L06 batch.py(PMX変換.bat の本体)を、.bat と同じ引数の形で動かす ----
    in6 = os.path.join(work, "入力 batch")
    os.makedirs(in6)
    names6 = ["stage(1).blend", "空白 入り（全角）.blend", "a,b;c=d.blend"]
    for n in names6:
        shutil.copy(a.blend, os.path.join(in6, n))
    shutil.copytree(a.textures, os.path.join(in6, "textures"))
    bak6 = os.path.join(in6, "stage(1).blend1")
    open(bak6, "w").write("x")
    miss6 = os.path.join(in6, "無い(なし).blend")
    batch = os.path.join(ddc, "stage2pmx", "batch.py")
    base6 = [a.blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", batch, "--"]
    rc, out = run(base6 + ["--no-preview", "--files"] + [os.path.join(in6, n) for n in names6] + [bak6, miss6], env_extra=envx, cwd=work)
    open(os.path.join(work, "L06.log"), "w", encoding="utf-8").write(out)
    R.check("L06.exit_code", rc == 1, "混在(成功3・失敗2)→ 終了コード 1", f"終了コード {rc}(1 のはず)")
    tail = summary_section(out)
    R.check("L06.summary_counts", "成功 3 件 / 失敗 2 件" in tail, "最後のまとめに『成功 3 件 / 失敗 2 件』", "まとめの件数が違う: " + tail[:160].replace("\n", " "))
    for n in names6:
        stem = os.path.splitext(n)[0]
        outd = os.path.join(in6, stem + "_PMX")
        pmx = os.path.join(outd, stem + ".pmx")
        okp = os.path.isfile(pmx) and os.path.isfile(os.path.join(outd, "report.json"))
        R.check(f"L06.outputs.{stem}", okp, f"『{n}』が変換できた(半角括弧・空白・区切り文字の名前)", f"『{n}』の出力が無い: {os.listdir(outd) if os.path.isdir(outd) else '(フォルダ無し)'}")
        if okp:
            R.check(f"L06.option_passed.{stem}", not os.path.isfile(os.path.join(outd, "プレビュー_変換後.png")),
                    "--no-preview が cli.py まで届いている", "オプションが届いていない(プレビューが作られた)")
    rc, out = run(base6 + ["--no-preview", "--files", os.path.join(in6, names6[0])], env_extra=envx, cwd=work)
    R.check("L06.all_ok_exit0", rc == 0 and "成功 1 件 / 失敗 0 件" in out, "全部成功 → 終了コード 0", f"rc={rc} out={out[-160:]!r}")
    rc, out = run(base6 + ["--files"], env_extra=envx, cwd=work)
    R.check("L06.no_files_exit2", rc == 2 and "指定されていません" in out, "ファイル無し → 終了コード 2 と案内", f"rc={rc} out={out[-160:]!r}")

    # 本体の dd にゴミを作っていない
    pyc = [os.path.join(b, d) for b, ds, _ in os.walk(dd) for d in ds if d == "__pycache__"]
    R.check("L05.dd_clean_after", not pyc, "テストの後も、配布フォルダ本体には __pycache__ を残していない", f"__pycache__ ができた: {pyc}")

    R.print_report(show=("FAIL", "WARN", "PASS"))
    if a.grade:
        R.save(a.grade)
    s = R.summary()
    print(f"[check_launchers] PASS={s['PASS']} FAIL={s['FAIL']} WARN={s['WARN']} SKIP={s['SKIP']}")
    return 1 if s["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
