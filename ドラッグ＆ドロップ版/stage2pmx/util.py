# -*- coding: utf-8 -*-
"""
util.py
-------
小さな共通部品。ここは bpy を import しない（単体でテストできるように）。
- Notes: 「自動で直したこと / 確認してほしいこと / 手作業が必要なこと」を集める入れ物と、進み具合の表示
- ファイル名・ボーン名の整形
"""

import hashlib
import os
import re
import sys
import time

from .i18n import T


# 別プロセスの Blender(変換・プレビュー描画)を起動するときに付ける引数。
#   --python-use-system-env: PYTHONPATH などの環境変数を Blender の Python に読ませる(下の child_env と組で使う)
BLENDER_CHILD_FLAGS = ["--factory-startup", "--python-use-system-env", "--python-exit-code", "1"]


def child_env(pkg_dir, extra=None):
    """別プロセスの Blender に渡す環境変数。パッケージの親フォルダを PYTHONPATH に入れて、cli.py / preview.py が
    通常の import でパッケージを読めるようにする(sys.path や sys.modules は書き換えない)。
    あわせて、利用者の site-packages を読まない・バイトコード(__pycache__)を書かない・文字コードは UTF-8 にする。"""
    env = os.environ.copy()
    parent = os.path.dirname(os.path.abspath(pkg_dir))
    old = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = parent + (os.pathsep + old if old else "")
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if extra:
        env.update(extra)
    return env


class Notes:
    """レポートに載せる3種類のメッセージを集める。同じ文は1回だけ。"""

    def __init__(self, quiet=False, plan_mode=False):
        self.auto_fixed = []
        self.warnings = []
        self.manual = []
        self.details = []            # [{"title","names"}] 本文では「ほか N 件」と省略した名前の全部(report.json と、変換レポート.txt の末尾の付録に載せる)
        self.quiet = quiet
        self.plan_mode = plan_mode   # True = 「チェックだけ」（まだ何も直していない。文末を「します」にする）
        self._t0 = time.time()

    @staticmethod
    def _add(lst, msg):
        if msg and msg not in lst:
            lst.append(msg)

    def fixed(self, msg, plan=None):
        """自動で直したこと。plan は「チェックだけ」のときに使う文（未来形）。"""
        self._add(self.auto_fixed, plan if (self.plan_mode and plan) else msg)

    def warn(self, msg, plan=None):
        """確認してほしいこと。plan は「チェックだけ」のときに使う文（未来形）。"""
        self._add(self.warnings, plan if (self.plan_mode and plan) else msg)

    def detail(self, title, names):
        """本文で名前を省略した一覧の全部を、付録として残す。同じ題名は1回だけ。"""
        names = [str(n) for n in names]
        if not names or any(d["title"] == title for d in self.details):
            return
        self.details.append({"title": title, "names": names})

    def need_manual(self, msg, plan=None):
        if self.plan_mode and plan:
            msg = plan
        elif self.plan_mode and msg:
            # 「チェックだけ」はまだ何も書き出していないので、現在形の文を未来形に直す
            msg = msg.replace(T('It is written as a plain color (gray) for now.'), T('Converting will write it as a plain color (gray).'))
        self._add(self.manual, msg)

    # 画面（モーダルタイマー）がログの末尾を読んで進み具合を出す。
    def progress(self, pct, msg):
        self.log("[PROGRESS] %d %s" % (int(pct), msg))

    def log(self, msg):
        if self.quiet:
            return
        try:
            print("[stage2pmx]" + (" " if not msg.startswith("[") else "") + msg)
            sys.stdout.flush()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# ファイル名
# ---------------------------------------------------------------------------

_ILLEGAL_FILE_CHARS = re.compile(r'[\\/:*?"<>|\x00-\x1f]')

# Windows がファイル名に使えない予約名（拡張子が付いていても同じ。Mac で作った .blend の画像名が原因で
# Windows に渡したときにテクスチャが開けなくなるのを防ぐ）
_WIN_RESERVED = frozenset(["CON", "PRN", "AUX", "NUL"]
                          + ["COM%d" % i for i in range(1, 10)] + ["LPT%d" % i for i in range(1, 10)])


def avoid_reserved_name(stem):
    """Windows の予約名(CON, PRN, AUX, NUL, COM1-9, LPT1-9)なら、後ろに _ を付けて避ける（'aux' -> 'aux_'）。"""
    head = str(stem).split(".")[0].strip()
    if head.upper() in _WIN_RESERVED:
        return head + "_" + str(stem)[len(head):]
    return stem


def safe_file_stem(name, fallback="Stage", maxlen=80):
    """出力ファイル名（フォルダ名）に使えるように整える。日本語はそのまま残す。"""
    s = _ILLEGAL_FILE_CHARS.sub("_", str(name or "")).strip(" .")
    s = s[:maxlen].strip(" .")
    return avoid_reserved_name(s or fallback)


def cp932_ok(text):
    """MMD(日本語版 Windows の ANSI アプリ)がファイル名・パスとして扱える文字だけか。"""
    try:
        str(text).encode("cp932")
        return True
    except UnicodeEncodeError:
        return False


def ascii_stem(name, maxlen=60):
    """ASCII の安全な名前にする。英数字と - _ . 以外は _ にする。
    元の名前に ASCII 以外が含まれていて、そのままだと情報が消えてしまうときは、
    元の名前から作った短い識別子を付けて、別の名前と重ならないようにする。"""
    name = str(name or "")
    base = re.sub(r"[^A-Za-z0-9_.\-]", "_", name)
    base = re.sub(r"_+", "_", base).strip("._-")
    non_ascii = any(ord(c) > 127 for c in name)
    if non_ascii or not base:
        h = hashlib.md5(name.encode("utf-8")).hexdigest()[:6]
        base = (base[: max(1, maxlen - 7)] + "_" + h) if base else ("tex_" + h)
    return avoid_reserved_name(base[:maxlen])


class UniqueNames:
    """大文字小文字を区別せず、重ならない名前を払い出す（ファイル名用）。"""

    def __init__(self):
        self._used = set()

    def take(self, stem, ext):
        cand = stem + ext
        n = 1
        while cand.lower() in self._used:
            n += 1
            cand = "%s_%d%s" % (stem, n, ext)
        self._used.add(cand.lower())
        return cand


def truncate_utf8(name, max_bytes):
    """UTF-8 で max_bytes バイト以内に切る（文字の途中では切らない）。"""
    raw = name.encode("utf-8")
    if len(raw) <= max_bytes:
        return name
    raw = raw[:max_bytes]
    while raw:
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raw = raw[:-1]
    return ""


def unique_strings(seq):
    seen = set()
    out = []
    for s in seq:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def check_writable(path):
    """フォルダを作って書き込めるか確かめる。書けるなら None、書けないなら利用者向けの説明文を返す。"""
    try:
        os.makedirs(path, exist_ok=True)
    except OSError as exc:
        return (T("Cannot create the output folder: %s\nCause: %s\n"
                  "Check for a file with the same name, read-only settings, permissions, syncing by OneDrive etc., or antivirus software, or choose another output folder.")
                % (path, _why(exc)))
    probe = os.path.join(path, ".stage2pmx_write_test_%d" % os.getpid())
    try:
        with open(probe, "wb") as f:
            f.write(b"x")
        os.remove(probe)
    except OSError as exc:
        return (T("Cannot write to the output folder: %s\nCause: %s\n"
                  "Check read-only settings, permissions, syncing by OneDrive etc., antivirus software, and free disk space, or choose another output folder.")
                % (path, _why(exc)))
    return None


def _why(exc):
    return (getattr(exc, "strerror", None) or str(exc) or type(exc).__name__)


def io_error_text(exc):
    """OSError を、初心者に伝わる1文にする（[Errno 28] のような生の表示を避ける）。"""
    return T("%s (check free disk space, folder permissions, and sync software such as OneDrive)") % _why(exc)


def human_path(p):
    try:
        home = os.path.expanduser("~")
        if p.startswith(home):
            return "~" + p[len(home):]
    except Exception:  # noqa: BLE001
        pass
    return p
