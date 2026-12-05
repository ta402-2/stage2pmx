# -*- coding: utf-8 -*-
"""
stage2pmx — Blender で作った MMD 用ステージ(.blend)を、ボタン1つで PMX にするアドオン。

v0.2 は MMD Tools を使わない。PMX の書き出しもこのアドオンだけで完結する（Blender にこれ1つ入れれば動く）。
- 3Dビュー右サイドバー「Stage→PMX」タブの「PMXに変換」を押すだけ。
- 開いている .blend は変更せず、一時コピーを別プロセスの Blender で処理する（cli.py）。
- 画面を固めないよう、モーダルタイマーで進み具合を出し、Esc でキャンセルできる。
"""

import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import unicodedata
import uuid

import bpy

# サブモジュール（cli.py からも stage2pmx.build のように使えるようにする）
from . import options as options_mod
from . import util
from . import pmx_model
from . import pmx_writer
from . import images
from . import materials
from . import bake
from . import collect
from . import parts
from . import build
from . import analyze
from . import report

bl_info = {
    "name": "Stage to PMX",
    "author": "ta402-2",
    "version": (0, 2, 1),
    "blender": (4, 2, 0),
    "location": "3Dビュー > サイドバー > Stage→PMX",
    "description": "MMD用ステージ(.blend)を、MMD Toolsなしでボタン1つでPMXに変換します",
    "category": "Import-Export",
}

_TIMEOUT_SEC = 3600
_STALE_TEMP_SEC = 24 * 3600
_RUNNING = {"on": False}      # 変換中か(二重起動を防ぐ。同じ出力フォルダに2本の変換が同時に書かないように)


# ---------------------------------------------------------------------------
# 設定（シーンに保存）
# ---------------------------------------------------------------------------

class STAGE2PMX_Settings(bpy.types.PropertyGroup):
    out_dir: bpy.props.StringProperty(
        name="出力フォルダ",
        description="PMX・テクスチャ・レポートの書き出し先。空なら、.blend と同じ場所の「<ファイル名>_PMX」フォルダ",
        subtype="DIR_PATH", default="",
    )
    show_advanced: bpy.props.BoolProperty(name="詳細設定", default=False)

    include_hidden: bpy.props.BoolProperty(
        name="隠したものも含める",
        description="【おすすめ: オフ】オフ: 画面に見えているものだけを PMX にします(下書き・配置用の仮オブジェクトは入りません)。"
                    "オン: 目/モニターのアイコンで隠したもの、レンダー無効のもの、チェックを外したコレクションの中身も全部入れます",
        default=False,
    )
    bake: bpy.props.BoolProperty(
        name="模様をベイクする",
        description="【おすすめ: オン】ノードで作った模様や頂点カラーを『ベイク』(模様を画像にする処理)して、MMD でも同じ模様にします。"
                    "材質が多いと時間がかかります。オフにすると速いですが、そういう材質は単色(灰色)になります",
        default=True,
    )
    bake_size: bpy.props.IntProperty(
        name="ベイクの画像サイズ(px)",
        description="小さい物のベイク画像の大きさ(px)。大きい物は『ベイクの細かさ』に応じて自動で大きくなります(上限 4096)。"
                    "1024=標準 / 512=軽くて速い(重いときは『ベイクの細かさ』も 0 に)。MMD は 4096 を超える画像を読めません",
        default=1024, min=64, max=4096, soft_max=2048,
    )
    bake_detail: bpy.props.FloatProperty(
        name="ベイクの細かさ(cm/px)",
        description="【おすすめ: 1.0】大きいオブジェクトほどベイク画像を自動で大きくして(上限 4096px)、画像の 1px がこの長さ(cm)以下になるようにします。"
                    "広い床や長い壁の模様がぼやけるのを防ぎます。数字を小さくすると細かくなりますが画像が大きくなります。"
                    "0 にすると自動調整をせず、全部『ベイクの画像サイズ』になります",
        default=1.0, min=0.0, max=20.0, soft_max=5.0, step=10, precision=1,
    )
    bake_lighting: bpy.props.BoolProperty(
        name="光と影もベイクする(実験的)",
        description="【おすすめ: オフ】Blender の影や光の当たりも模様に入れます。MMD でも光と影がつくので二重になり、暗く見えやすくなります。実験的な機能です",
        default=False,
    )
    part_bones: bpy.props.BoolProperty(
        name="パーツごとにボーンを作る",
        description="【おすすめ: オン】ステージの部品(一番上の親オブジェクト1つ=1パーツ)ごとにボーンを1本作り、MMD で部品ごとに動かせます。"
                    "オフだと『全ての親』1本だけで、動かせるのはステージ全体だけです",
        default=True,
    )
    part_morphs: bpy.props.BoolProperty(
        name="パーツごとの「非表示」モーフを作る",
        description="【おすすめ: オン】MMD の『表情操作』→『その他』のスライダーで、部品を1つずつ消せます。"
                    "そのかわり材質がパーツごとに分かれて数が増えます(材質が多いと MMD が重くなります)。"
                    "オフにすると同じ材質をまとめて軽くなりますが、部品は消せません",
        default=True,
    )
    part_group: bpy.props.EnumProperty(
        name="パーツのまとめ方",
        description="部品の分け方。自動=ふつうは部品(一番上の親オブジェクト)ごと、100個を超えるときだけコレクションごとにまとめる",
        items=[
            ("auto", "自動", "パーツが100個を超えるときだけ、シーンコレクション直下のコレクション単位にまとめる"),
            ("object", "オブジェクト単位", "一番上の親オブジェクトごと"),
            ("collection", "コレクション単位", "シーンコレクション直下のコレクションごと"),
        ],
        default="auto",
    )
    split: bpy.props.EnumProperty(
        name="重いステージの分割",
        description="頂点が多すぎると MMD が重く、落ちやすくなります。『自動で分ける』にすると PMX が複数できます。"
                    "MMD では全部のモデルを同じ位置(原点)に読み込むと元のステージになります",
        items=[("none", "しない", "1つの PMX にする"), ("auto", "自動で分ける", "頂点数が多いとき、パーツ単位で複数の PMX に分ける")],
        default="none",
    )
    split_max: bpy.props.IntProperty(
        name="1つのPMXの頂点数の上限",
        description="これを超えそうなときに PMX を分けます(目安: 30万)。頂点数は、Blender のビューポートのオーバーレイ→統計でも見られます",
        default=300000, min=1000,
    )
    scale: bpy.props.FloatProperty(
        name="スケール", description="Blender の 1m を MMD の何単位にするか。MMD の1単位は約8cm なので 12.5 が人の大きさと合います。ふつうは変えません",
        default=12.5, min=0.001,
    )
    flat_linear: bpy.props.BoolProperty(
        name="単色の色を Blender の数値のまま書く",
        description="【ふつうはオフ】オフ: 単色の色を、画面で見える値(sRGB)に直して PMX に書きます。画像の材質と同じ明るさになり、Blender の見た目に近づきます。"
                    "オン: Blender の色の数値をそのまま書きます(MMD Tools と同じ。MMD では単色の材質だけ暗く見えます)",
        default=False,
    )
    preview: bpy.props.BoolProperty(
        name="変換前後のプレビュー画像を作る",
        description="出力フォルダに、プレビュー_変換前.png(Blenderの見た目)・プレビュー_変換後.png(PMXの見た目)・プレビュー_比較.png を作ります。"
                    "少し時間が増えます。作れなくても変換は成功します",
        default=True,
    )
    model_name: bpy.props.StringProperty(
        name="モデル名", description="PMXのファイル名とモデル名。空なら .blend のファイル名", default="",
    )

    last_summary: bpy.props.StringProperty(default="", options={"SKIP_SAVE"})
    last_out_dir: bpy.props.StringProperty(default="", options={"SKIP_SAVE"})
    last_ok: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})


# ---------------------------------------------------------------------------
# ポップアップ・フォルダ/ファイルを開く
# ---------------------------------------------------------------------------

def _cols(ch):
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _wrap(line, cols=62):
    """全角を2桁と数えて、ポップアップの幅に収まるように折り返す。"""
    out, cur, n = [], "", 0
    for ch in line:
        w = _cols(ch)
        if n + w > cols and cur:
            out.append(cur)
            cur, n = "  ", 2
        cur += ch
        n += w
    out.append(cur)
    return out


class STAGE2PMX_OT_show_popup(bpy.types.Operator):
    bl_idname = "stage2pmx.show_popup"
    bl_label = "Stage→PMX"
    bl_options = {"INTERNAL"}

    message: bpy.props.StringProperty(default="")
    out_dir: bpy.props.StringProperty(default="")
    report_path: bpy.props.StringProperty(default="")
    preview_path: bpy.props.StringProperty(default="")

    def execute(self, context):
        return {"FINISHED"}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=560)

    def draw(self, context):
        layout = self.layout
        shown = 0
        for line in self.message.split("\n"):
            for part in (_wrap(line) if line else [" "]):
                if shown >= 40:
                    break
                layout.label(text=part)
                shown += 1
        if self.out_dir or self.report_path or self.preview_path:
            layout.separator()
        if self.out_dir:
            op = layout.operator("stage2pmx.open_folder", icon="FILE_FOLDER")
            op.path = self.out_dir
        if self.report_path:
            op = layout.operator("stage2pmx.open_file", text="レポートを開く", icon="TEXT")
            op.path = self.report_path
        if self.preview_path:
            op = layout.operator("stage2pmx.open_file", text="プレビューを開く", icon="IMAGE_DATA")
            op.path = self.preview_path


def _show_popup(message, out_dir="", report_path="", preview_path=""):
    try:
        bpy.ops.stage2pmx.show_popup("INVOKE_DEFAULT", message=message, out_dir=out_dir or "",
                                     report_path=report_path or "", preview_path=preview_path or "")
    except Exception:  # noqa: BLE001
        print("[stage2pmx] " + message)


class STAGE2PMX_OT_open_folder(bpy.types.Operator):
    bl_idname = "stage2pmx.open_folder"
    bl_label = "出力フォルダを開く"
    bl_description = "PMX・レポートの出力先フォルダをファイルブラウザで開きます"

    path: bpy.props.StringProperty(default="")

    def execute(self, context):
        p = self.path or context.scene.stage2pmx.last_out_dir
        if not p or not os.path.isdir(p):
            self.report({"WARNING"}, "出力フォルダがまだありません")
            return {"CANCELLED"}
        try:
            bpy.ops.wm.path_open(filepath=p)
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, "フォルダを開けませんでした: %s" % exc)
            return {"CANCELLED"}
        return {"FINISHED"}


class STAGE2PMX_OT_open_file(bpy.types.Operator):
    bl_idname = "stage2pmx.open_file"
    bl_label = "ファイルを開く"
    bl_description = "レポート・プレビュー画像を、普段使っているアプリで開きます"
    bl_options = {"INTERNAL"}

    path: bpy.props.StringProperty(default="")

    def execute(self, context):
        if not self.path or not os.path.isfile(self.path):
            self.report({"WARNING"}, "ファイルが見つかりません")
            return {"CANCELLED"}
        try:
            bpy.ops.wm.path_open(filepath=self.path)
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, "ファイルを開けませんでした: %s" % exc)
            return {"CANCELLED"}
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# 実行（一時コピーを別プロセスの Blender で処理）
# ---------------------------------------------------------------------------

def _popen_kwargs():
    kw = {}
    if hasattr(subprocess, "CREATE_NO_WINDOW"):   # Windows: 黒いコンソール窓を出さない
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    else:
        kw["start_new_session"] = True            # 止めるとき、孫プロセス(プレビューの描画)ごと止められるように
    return kw


def _kill_tree(proc):
    """変換の子プロセスと、その子(プレビューを描く Blender)をまとめて止める。"""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except Exception:  # noqa: BLE001
        try:
            proc.terminate()
        except Exception:  # noqa: BLE001
            pass
    try:
        proc.wait(timeout=5)
    except Exception:  # noqa: BLE001
        try:
            if os.name != "nt":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except Exception:  # noqa: BLE001
            pass


def _sweep_old_temp():
    """前回、Blender が落ちるなどして残った一時フォルダ(.blend のコピー入り)を、1日以上前のものだけ掃除する。"""
    base = tempfile.gettempdir()
    now = time.time()
    try:
        names = os.listdir(base)
    except OSError:
        return
    for name in names:
        if not name.startswith("stage2pmx_"):
            continue
        p = os.path.join(base, name)
        try:
            if os.path.isdir(p) and now - os.path.getmtime(p) > _STALE_TEMP_SEC:
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


def _default_out_dir():
    p = bpy.data.filepath
    if not p:
        return ""
    stem = os.path.splitext(os.path.basename(p))[0] or "Stage"
    return os.path.join(os.path.dirname(os.path.abspath(p)), stem + "_PMX")


def _build_command(settings, tmp_blend, out_dir, mode, run_id):
    cli = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cli.py")
    cmd = [bpy.app.binary_path, "-b", tmp_blend, "--factory-startup", "--python-exit-code", "1", "-P", cli, "--",
           "--out", out_dir, "--scale", str(settings.scale), "--bake-size", str(settings.bake_size),
           "--bake-detail", str(settings.bake_detail),
           "--part-group", settings.part_group, "--split", settings.split, "--split-max", str(settings.split_max),
           "--run-id", run_id]
    if bpy.data.filepath:
        cmd += ["--source-blend", bpy.data.filepath]
    name = settings.model_name.strip()
    if name:
        cmd += ["--model-name", name]
    elif bpy.data.filepath:
        cmd += ["--model-name", os.path.splitext(os.path.basename(bpy.data.filepath))[0]]
    if mode == "check":
        cmd.append("--check-only")
    if settings.include_hidden:
        cmd.append("--include-hidden")
    if not settings.bake:
        cmd.append("--no-bake")
    if settings.bake_lighting:
        cmd.append("--bake-lighting")
    if not settings.part_bones:
        cmd.append("--no-part-bones")
    if not settings.part_morphs:
        cmd.append("--no-part-morphs")
    if not settings.preview:
        cmd.append("--no-preview")
    if settings.flat_linear:
        cmd.append("--flat-linear")
    return cmd


class _RunnerBase:
    MODE = "convert"

    _timer = None
    _proc = None
    _log_fp = None
    _log_path = None
    _tmp_dir = None
    _out_dir = None
    _t0 = None
    _run_id = None
    _owns_running = False

    # -- 起動 ---------------------------------------------------------------
    def execute(self, context):
        if _RUNNING["on"]:
            self.report({"ERROR"}, "すでに変換(またはチェック)中です。終わるまで待つか、Esc で中止してください")
            return {"CANCELLED"}
        settings = context.scene.stage2pmx
        out_dir = bpy.path.abspath(settings.out_dir) if settings.out_dir else _default_out_dir()
        if not out_dir:
            self.report({"ERROR"}, ".blend を保存するか、出力フォルダを指定してください")
            return {"CANCELLED"}
        out_dir = os.path.abspath(out_dir)
        err = util.check_writable(out_dir)
        if err is not None:
            self.report({"ERROR"}, err.splitlines()[0])
            _show_popup(err)
            return {"CANCELLED"}

        _sweep_old_temp()
        tmp_dir = tempfile.mkdtemp(prefix="stage2pmx_")
        tmp_blend = os.path.join(tmp_dir, "work.blend")
        try:
            # 相対パスの画像が、コピー先からでも元のファイルを指し続けるように relative_remap=True
            bpy.ops.wm.save_as_mainfile(filepath=tmp_blend, copy=True, relative_remap=True)
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self.report({"ERROR"}, "作業用コピーの保存に失敗しました: %s" % exc)
            return {"CANCELLED"}

        # 出力はパイプではなくファイルへ（パイプが詰まって子プロセスが止まるのを避ける）
        log_path = os.path.join(tmp_dir, "log.txt")
        try:
            log_fp = open(log_path, "wb")
        except OSError as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self.report({"ERROR"}, "ログファイルを作れませんでした: %s" % exc)
            return {"CANCELLED"}
        run_id = uuid.uuid4().hex
        cmd = _build_command(settings, tmp_blend, out_dir, self.MODE, run_id)
        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"   # 日本語のメッセージが Windows でも文字化けしないように
            env["PYTHONUTF8"] = "1"
            proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env, **_popen_kwargs())
        except Exception as exc:  # noqa: BLE001
            log_fp.close()
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self.report({"ERROR"}, "変換プロセスを起動できませんでした: %s" % exc)
            return {"CANCELLED"}

        self._proc, self._log_fp, self._log_path = proc, log_fp, log_path
        self._tmp_dir, self._out_dir, self._t0, self._run_id = tmp_dir, out_dir, time.time(), run_id
        _RUNNING["on"] = True
        self._owns_running = True

        if bpy.app.background or context.window is None:
            return self._wait_and_finish(context)
        context.window_manager.modal_handler_add(self)
        self._timer = context.window_manager.event_timer_add(0.4, window=context.window)
        try:
            context.window_manager.progress_begin(0, 100)
        except Exception:  # noqa: BLE001
            pass
        self._status(context, 0, "準備中")
        return {"RUNNING_MODAL"}

    # -- 進行中 ----------------------------------------------------------------
    def modal(self, context, event):
        if event.type == "ESC":
            self._abort(context)
            self.report({"WARNING"}, "中止しました")
            _show_popup("中止しました。出力フォルダの .pmx や textures は途中のものかもしれません。"
                        "使わずに、もう一度『PMXに変換』を押してください(開いている .blend は変更されていません)。",
                        self._out_dir or "")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        if self._proc.poll() is None:
            if time.time() - self._t0 > _TIMEOUT_SEC:
                out_dir = self._out_dir
                self._abort(context)
                self.report({"ERROR"}, "タイムアウトしました")
                _show_popup("処理が60分を超えたため中止しました。『詳細設定』の『ベイクの画像サイズ(px)』を小さくする、"
                            "または『模様をベイクする』をオフにして、もう一度試してください。"
                            "出力フォルダの .pmx や textures は途中のものかもしれません(使わないでください)。", out_dir or "")
                return {"CANCELLED"}
            pct, msg = self._progress()
            self._status(context, pct, msg)
            return {"PASS_THROUGH"}
        self._close_log()
        res = self._finish(self._proc.returncode, context)
        self._cleanup(context)
        return res

    def cancel(self, context):
        self._abort(context)

    # -- 内部 ----------------------------------------------------------------
    def _status(self, context, pct, msg):
        label = "チェック" if self.MODE == "check" else "変換"
        try:
            context.workspace.status_text_set("stage2pmx %s中: %s (%d%%) ... Escで中止" % (label, msg, pct))
            context.window_manager.progress_update(int(pct))
        except Exception:  # noqa: BLE001
            pass

    def _progress(self):
        """子プロセスのログの末尾から、最後の進み具合を読む。"""
        try:
            with open(self._log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 6000))
                tail = f.read().decode("utf-8", errors="replace").splitlines()
        except OSError:
            return 0, "準備中"
        for line in reversed(tail):
            if "[PROGRESS]" in line:
                rest = line.split("[PROGRESS]", 1)[1].strip()
                parts = rest.split(" ", 1)
                try:
                    return int(parts[0]), (parts[1] if len(parts) > 1 else "")
                except ValueError:
                    continue
        return 0, "準備中"

    def _abort(self, context):
        if self._proc is not None:
            if self._proc.poll() is None:
                _kill_tree(self._proc)
        self._close_log()
        if self._out_dir:
            try:
                build.cleanup_partial_outputs(self._out_dir)   # 書き出し途中で止めたときの一時ファイル
            except Exception:  # noqa: BLE001
                pass
        self._cleanup(context)

    def _close_log(self):
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            except Exception:  # noqa: BLE001
                pass
            self._log_fp = None

    def _cleanup(self, context):
        if self._timer is not None:
            try:
                context.window_manager.event_timer_remove(self._timer)
            except Exception:  # noqa: BLE001
                pass
            self._timer = None
        try:
            context.workspace.status_text_set(None)
            context.window_manager.progress_end()
        except Exception:  # noqa: BLE001
            pass
        if self._tmp_dir:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None
        if self._owns_running:
            _RUNNING["on"] = False
            self._owns_running = False

    def _wait_and_finish(self, context):
        try:
            self._proc.wait(timeout=_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            self._abort(context)
            self.report({"ERROR"}, "タイムアウトしました")
            return {"CANCELLED"}
        self._close_log()
        res = self._finish(self._proc.returncode, context)
        self._cleanup(context)
        return res

    def _log_tail(self, n=30):
        try:
            with open(self._log_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read().strip().splitlines()[-n:]
        except OSError:
            return []

    def _save_log(self, out_dir, name):
        """失敗したとき、ログを出力フォルダに残す(一時フォルダはこのあと消えるので)。戻り値: 残せたか"""
        try:
            shutil.copyfile(self._log_path, os.path.join(out_dir, name))
            return True
        except OSError:
            return False

    def _finish(self, returncode, context):
        settings = context.scene.stage2pmx
        out_dir = self._out_dir
        data = None
        rj = os.path.join(out_dir, "report.json")
        if os.path.isfile(rj):
            try:
                with open(rj, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                data = None
        if data is not None and data.get("run_id") != self._run_id:
            data = None      # 前回(または別の実行)の古い結果。今回の結果ではない
        check = self.MODE == "check"
        what = "チェック" if check else "変換"
        log_name = "診断ログ.txt" if check else "変換ログ.txt"
        lines = []
        if data is None:
            tail = self._log_tail(60)
            friendly = [ln.split("[stage2pmx][ERROR]", 1)[1].strip() for ln in tail if "[stage2pmx][ERROR]" in ln]
            saved = self._save_log(out_dir, log_name)
            lines.append("%sに失敗しました。" % what)
            if friendly:
                lines.extend(friendly[-3:])
            if saved:
                lines.append("出力フォルダの『%s』を、作者に渡してください(開いている .blend は変更されていません)。" % log_name)
            else:
                lines.append("開いている .blend は変更されていません。次のログを作者に渡してください。")
                lines.extend(tail[-8:])
            settings.last_ok = False
            settings.last_summary = "失敗しました(出力フォルダの %s を作者に渡してください)" % log_name
            settings.last_out_dir = out_dir
            self.report({"ERROR"}, "失敗しました")
            _show_popup("\n".join(lines), out_dir, os.path.join(out_dir, log_name) if saved else "")
            return {"CANCELLED"}

        c = data.get("counts", {})
        manual = data.get("manual", [])
        n_man, n_warn = len(manual), len(data.get("warnings", []))
        ok = bool(data.get("ok")) and (check or returncode == 0)
        rep_name = "診断レポート.txt" if check else "変換レポート.txt"
        rep_path = os.path.join(out_dir, rep_name)
        pv = data.get("previews") or {}
        pv_path = pv.get("compare") or ""
        if check:
            lines.append("チェックが終わりました(.blendは変更していません。PMXは作っていません)")
            lines.append("変換すると: 頂点 %s / 材質 %s / パーツ %d / ボーン %s / モーフ %s" % (
                c.get("vertices"), c.get("materials"), len(data.get("parts", [])), c.get("bones"), c.get("morphs")))
        elif ok:
            if n_man:
                lines.append("変換は完了しました。MMD で読み込めますが、直したほうがよい所が %d 件あります" % n_man)
            else:
                lines.append("変換が完了しました。そのまま MMD で読み込めます")
            for p in data.get("pmx_files", [])[:4]:
                lines.append("PMX: %s" % os.path.basename(p))
            lines.append("頂点 %s / 材質 %s / パーツ %d / 所要 %.1f秒" % (
                c.get("vertices"), c.get("materials"), len(data.get("parts", [])), data.get("elapsed_sec", 0)))
        else:
            lines.append("変換を完了できませんでした")
            for m in manual[:2]:
                lines.append(m.split("\n")[0])
        lines.append("")
        if n_man:
            lines.append("手作業が必要なこと: %d件" % n_man)
            for m in manual[:3]:
                lines.append("  ・" + m.split("\n")[0])
            if n_man > 3:
                lines.append("  ほか %d件(%s を見てください)" % (n_man - 3, rep_name))
        if n_warn:
            lines.append("確認してほしいこと: %d件 → %s の『確認してほしいこと』を見てください" % (n_warn, rep_name))
        if not n_man and not n_warn:
            lines.append("手作業が必要なこと・確認してほしいことはありません")
        lines.append("レポート: %s" % rep_name)
        if pv_path:
            lines.append("プレビュー: %s(左が変換前、右が変換後)" % os.path.basename(pv_path))
        if check:
            summary = "%s / 手作業が要りそう %d件・確認 %d件" % ("完了" if ok else "失敗", n_man, n_warn)
        else:
            summary = "%s / 手作業 %d件・確認 %d件" % ("成功" if ok else "失敗", n_man, n_warn)
        settings.last_ok, settings.last_out_dir = ok, out_dir
        settings.last_summary = ("前回のチェック: " if check else "前回の変換: ") + summary
        self.report({"INFO"} if ok else {"ERROR"}, ("チェック完了" if check else "変換が完了しました") if ok else "変換に失敗しました")
        _show_popup("\n".join(lines), out_dir, rep_path if os.path.isfile(rep_path) else "",
                    pv_path if (pv_path and os.path.isfile(pv_path)) else "")
        return {"FINISHED"} if ok else {"CANCELLED"}


class STAGE2PMX_OT_convert(_RunnerBase, bpy.types.Operator):
    bl_idname = "stage2pmx.convert"
    bl_label = "PMXに変換"
    bl_description = ("ステージを PMX に変換します。出力フォルダに <名前>.pmx・textures フォルダ・変換レポート.txt ができます。"
                      "開いている .blend は変更しません。Esc で中止できます")
    MODE = "convert"


class STAGE2PMX_OT_check(_RunnerBase, bpy.types.Operator):
    bl_idname = "stage2pmx.check"
    bl_label = "変換前チェック"
    bl_description = ("PMX は作らずに、変換したらどうなるかと、手作業が要りそうな所を調べます。"
                      "出力フォルダに 診断レポート.txt だけを作ります。.blend は変更しません")
    MODE = "check"


# ---------------------------------------------------------------------------
# サイドバー
# ---------------------------------------------------------------------------

class STAGE2PMX_PT_panel(bpy.types.Panel):
    bl_label = "Stage→PMX"
    bl_idname = "STAGE2PMX_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stage→PMX"

    def draw(self, context):
        layout = self.layout
        s = context.scene.stage2pmx

        layout.prop(s, "out_dir", text="出力フォルダ")
        if not s.out_dir:
            d = _default_out_dir()
            layout.label(
                text=("空欄のとき: .blend と同じ場所の「%s」" % os.path.basename(d)) if d
                else ".blend を保存するか、上で出力フォルダを指定してください",
                icon="INFO")

        col = layout.column()
        col.scale_y = 2.0
        col.operator("stage2pmx.convert", icon="EXPORT")
        layout.operator("stage2pmx.check", icon="VIEWZOOM")

        if s.last_summary:
            box = layout.box()
            box.label(text=s.last_summary, icon="CHECKMARK" if s.last_ok else "ERROR")
            op = box.operator("stage2pmx.open_folder", icon="FILE_FOLDER")
            op.path = s.last_out_dir

        layout.separator()
        row = layout.row()
        row.prop(s, "show_advanced", icon="TRIA_DOWN" if s.show_advanced else "TRIA_RIGHT", emboss=False)
        if s.show_advanced:
            box = layout.box()
            box.label(text="迷ったら何も変えずに「PMXに変換」でOKです", icon="INFO")
            box.separator()
            box.label(text="対象")
            box.prop(s, "include_hidden")
            box.separator()
            box.label(text="模様(ベイク)")
            box.prop(s, "bake")
            r = box.row()
            r.enabled = s.bake
            r.prop(s, "bake_size")
            r = box.row()
            r.enabled = s.bake
            r.prop(s, "bake_detail")
            r = box.row()
            r.enabled = s.bake
            r.prop(s, "bake_lighting")
            if not s.bake:
                box.label(text="  ↑ 『模様をベイクする』をオンにすると選べます")
            box.separator()
            box.label(text="MMD で動かす・消す")
            box.prop(s, "part_bones")
            box.prop(s, "part_morphs")
            box.prop(s, "part_group")
            box.separator()
            box.label(text="重いステージ")
            box.prop(s, "split")
            r = box.row()
            r.enabled = s.split == "auto"
            r.prop(s, "split_max")
            if s.split != "auto":
                box.label(text="  ↑ 『自動で分ける』にすると選べます")
            box.separator()
            box.label(text="その他")
            box.prop(s, "scale")
            box.prop(s, "flat_linear")
            box.prop(s, "preview")
            box.prop(s, "model_name")


def _menu_export(self, context):
    self.layout.operator("stage2pmx.convert", text="Stage→PMX (.pmx)  ※出力先は「Stage→PMX」タブの設定に従います")


# ---------------------------------------------------------------------------
# 登録
# ---------------------------------------------------------------------------

classes = (
    STAGE2PMX_Settings,
    STAGE2PMX_OT_show_popup,
    STAGE2PMX_OT_open_folder,
    STAGE2PMX_OT_open_file,
    STAGE2PMX_OT_convert,
    STAGE2PMX_OT_check,
    STAGE2PMX_PT_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.stage2pmx = bpy.props.PointerProperty(type=STAGE2PMX_Settings)
    bpy.types.TOPBAR_MT_file_export.append(_menu_export)


def unregister():
    try:
        bpy.types.TOPBAR_MT_file_export.remove(_menu_export)
    except Exception:  # noqa: BLE001
        pass
    del bpy.types.Scene.stage2pmx
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
