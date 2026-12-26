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
from . import i18n
from .i18n import T
from .util import child_env
from . import collect
from . import parts
from . import build
from . import analyze
from . import report

bl_info = {
    "name": "Stage to PMX",
    "author": "ta402-2",
    "version": (0, 2, 2),
    "blender": (4, 2, 0),
    "location": "3D View > Sidebar > Stage→PMX",
    "description": "Convert an MMD stage (.blend) to PMX with one button, without MMD Tools",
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
        name="Output folder",
        description="Where to write the PMX, textures and reports. If empty, a '<file name>_PMX' folder is created next to the .blend",
        subtype="DIR_PATH", default="",
    )
    show_advanced: bpy.props.BoolProperty(name="Advanced settings", default=False)

    include_hidden: bpy.props.BoolProperty(
        name="Include hidden objects",
        description="[Recommended: off] Off: only what is visible goes into the PMX (drafts and temporary layout objects are left out). "
                    "On: also includes objects hidden with the eye or monitor icon, objects disabled for rendering, and the contents of unchecked collections",
        default=False,
    )
    bake: bpy.props.BoolProperty(
        name="Bake materials",
        description="[Recommended: on] Bakes node patterns and vertex colors (turns them into images) so they look the same in MMD. "
                    "Takes time with many materials. Off is faster, but those materials become plain gray",
        default=True,
    )
    bake_size: bpy.props.IntProperty(
        name="Bake image size (px)",
        description="Bake image size (px) for small objects. Large objects get bigger images automatically based on 'Bake detail (cm/px)' (up to 4096). 1024 = standard / 512 = light and fast (if still heavy, also set 'Bake detail (cm/px)' to 0). MMD cannot read images larger than 4096",
        default=1024, min=64, max=4096, soft_max=2048,
    )
    bake_detail: bpy.props.FloatProperty(
        name="Bake detail (cm/px)",
        description="[Recommended: 1.0] Enlarges bake images for large objects (up to 4096 px) so that 1 px covers no more than this length (cm). Keeps patterns on wide floors and long walls from getting blurry. Smaller values give finer detail but larger images. 0 turns off the automatic sizing and uses 'Bake image size (px)' for everything",
        default=1.0, min=0.0, max=20.0, soft_max=5.0, step=10, precision=1,
    )
    bake_lighting: bpy.props.BoolProperty(
        name="Bake lighting too (experimental)",
        description="[Recommended: off] Also bakes Blender's shadows and lighting into the patterns. "
                    "MMD adds its own light and shadow, so they double up and tend to look dark. Experimental",
        default=False,
    )
    part_bones: bpy.props.BoolProperty(
        name="Bone per part",
        description="[Recommended: on] Creates one bone for each part of the stage (one top-level parent object = one part) so you can move parts in MMD. "
                    "Off: there is only the root bone, so only the whole stage can move",
        default=True,
    )
    part_morphs: bpy.props.BoolProperty(
        name="Hide morph per part",
        description="[Recommended: on] Lets you hide parts one by one with sliders in MMD's Facial Manipulation panel, under 'Other'. Materials are split per part, so their number grows (many materials make MMD slow). Off: identical materials are merged and it gets lighter, but parts cannot be hidden",
        default=True,
    )
    part_group: bpy.props.EnumProperty(
        name="Part grouping",
        description='How to group objects into parts. Auto: normally one part per top-level parent object; grouped by collection only when there would be more than 100 parts',
        items=[
            ("auto", "Auto grouping", "Group by the collections directly under the Scene Collection only when there are more than 100 parts"),
            ("object", "By top-level object", "One part per top-level parent object"),
            ("collection", "By top-level collection", "One part per collection directly under the Scene Collection"),
        ],
        default="auto",
    )
    split: bpy.props.EnumProperty(
        name="Split heavy stages",
        description="Too many vertices make MMD slow and prone to crashing. 'Split automatically' produces several PMX files. "
                    "Load all of them at the same position (origin) in MMD to get the original stage",
        items=[("none", "Don't split", "Make a single PMX"), ("auto", "Split automatically", "When there are many vertices, split into several PMX files by part")],
        default="none",
    )
    split_max: bpy.props.IntProperty(
        name="Max vertices per PMX",
        description='Split the PMX when it would exceed this (rule of thumb: 300,000). You can see vertex counts in Blender under Viewport Overlays > Statistics',
        default=300000, min=1000,
    )
    scale: bpy.props.FloatProperty(
        name="PMX scale", description="How many MMD units 1 m in Blender becomes. One MMD unit is about 8 cm, "
                                      "so 12.5 matches human size. Normally leave it as is",
        default=12.5, min=0.001,
    )
    flat_linear: bpy.props.BoolProperty(
        name="Write plain colors as raw Blender values",
        description="[Recommended: off] Off: plain colors are converted to the values you see on screen (sRGB) in the PMX, matching the brightness of image materials and looking closer to Blender. On: writes Blender's color values as they are (same as MMD Tools; only plain-color materials look dark in MMD)",
        default=False,
    )
    preview: bpy.props.BoolProperty(
        name="Make before/after preview images",
        description="Creates preview_before.png (Blender look), preview_after.png (PMX look) and preview_compare.png in the output folder. "
                    "Takes a little longer. The conversion still succeeds if they cannot be made",
        default=True,
    )
    model_name: bpy.props.StringProperty(
        name="PMX model name", description='PMX file name and model name. If empty, the .blend file name is used', default="",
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
    """全角を2桁と数えて、ポップアップの幅に収まるように折り返す(英語の単語は途中で切らず、直前の空白で折る)。"""
    out, cur, n = [], "", 0
    for ch in line:
        w = _cols(ch)
        if n + w > cols and cur:
            cut = cur.rfind(" ", 2)
            if ch != " " and cut > 2 and len(cur) - cut < 24:
                out.append(cur[:cut].rstrip())
                cur = "  " + cur[cut + 1:]
                n = sum(_cols(c) for c in cur)
            else:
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
            op = layout.operator("stage2pmx.open_file", text="Open report", icon="TEXT")
            op.path = self.report_path
        if self.preview_path:
            op = layout.operator("stage2pmx.open_file", text="Open preview", icon="IMAGE_DATA")
            op.path = self.preview_path


def _show_popup(message, out_dir="", report_path="", preview_path=""):
    try:
        bpy.ops.stage2pmx.show_popup("INVOKE_DEFAULT", message=message, out_dir=out_dir or "",
                                     report_path=report_path or "", preview_path=preview_path or "")
    except Exception:  # noqa: BLE001
        print("[stage2pmx] " + message)


class STAGE2PMX_OT_open_folder(bpy.types.Operator):
    bl_idname = "stage2pmx.open_folder"
    bl_label = "Open output folder"
    bl_description = "Open the output folder for the PMX and reports in your system's file manager"

    path: bpy.props.StringProperty(default="")

    def execute(self, context):
        i18n.set_language("auto")
        p = self.path or context.scene.stage2pmx.last_out_dir
        if not p or not os.path.isdir(p):
            self.report({"WARNING"}, T("The output folder does not exist yet"))
            return {"CANCELLED"}
        try:
            bpy.ops.wm.path_open(filepath=p)
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, T("Could not open the folder: %s") % exc)
            return {"CANCELLED"}
        return {"FINISHED"}


class STAGE2PMX_OT_open_file(bpy.types.Operator):
    bl_idname = "stage2pmx.open_file"
    bl_label = "Open a file"
    bl_description = "Open a report or preview image in your usual app"
    bl_options = {"INTERNAL"}

    path: bpy.props.StringProperty(default="")

    def execute(self, context):
        i18n.set_language("auto")
        if not self.path or not os.path.isfile(self.path):
            self.report({"WARNING"}, T("File not found"))
            return {"CANCELLED"}
        try:
            bpy.ops.wm.path_open(filepath=self.path)
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, T("Could not open the file: %s") % exc)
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
    cmd = [bpy.app.binary_path, "-b", tmp_blend, "--factory-startup", "--python-use-system-env", "--python-exit-code", "1", "-P", cli, "--",
           "--out", out_dir, "--scale", str(settings.scale), "--bake-size", str(settings.bake_size),
           "--bake-detail", str(settings.bake_detail),
           "--part-group", settings.part_group, "--split", settings.split, "--split-max", str(settings.split_max),
           "--run-id", run_id, "--lang", i18n.set_language("auto")]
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
        i18n.set_language("auto")
        if _RUNNING["on"]:
            self.report({"ERROR"}, T("A conversion (or check) is already running. Wait for it to finish, or press Esc to cancel"))
            return {"CANCELLED"}
        settings = context.scene.stage2pmx
        out_dir = bpy.path.abspath(settings.out_dir) if settings.out_dir else _default_out_dir()
        if not out_dir:
            self.report({"ERROR"}, T("Save the .blend or choose an output folder"))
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
            self.report({"ERROR"}, T("Failed to save the working copy: %s") % exc)
            return {"CANCELLED"}

        # 出力はパイプではなくファイルへ（パイプが詰まって子プロセスが止まるのを避ける）
        log_path = os.path.join(tmp_dir, "log.txt")
        try:
            log_fp = open(log_path, "wb")
        except OSError as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self.report({"ERROR"}, T("Could not create the log file: %s") % exc)
            return {"CANCELLED"}
        run_id = uuid.uuid4().hex
        cmd = _build_command(settings, tmp_blend, out_dir, self.MODE, run_id)
        try:
            env = child_env(os.path.dirname(os.path.abspath(__file__)))   # PYTHONPATH(パッケージの親)・UTF-8・__pycache__ を書かない
            proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env, **_popen_kwargs())
        except Exception as exc:  # noqa: BLE001
            log_fp.close()
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self.report({"ERROR"}, T("Could not start the conversion process: %s") % exc)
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
        self._status(context, 0, T("Preparing"))
        return {"RUNNING_MODAL"}

    # -- 進行中 ----------------------------------------------------------------
    def modal(self, context, event):
        i18n.set_language("auto")
        if event.type == "ESC":
            self._abort(context)
            self.report({"WARNING"}, T("Canceled"))
            _show_popup(T("Canceled. The .pmx and textures in the output folder may be incomplete. "
                          "Do not use them; press 'Convert to PMX' again (the open .blend has not been changed)."),
                        self._out_dir or "")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        if self._proc.poll() is None:
            if time.time() - self._t0 > _TIMEOUT_SEC:
                out_dir = self._out_dir
                self._abort(context)
                self.report({"ERROR"}, T("Timed out"))
                _show_popup(T("Stopped because processing took more than 60 minutes. Lower 'Bake image size (px)' in 'Advanced settings', "
                              "or turn off 'Bake materials', and try again. "
                              "The .pmx and textures in the output folder may be incomplete (do not use them)."), out_dir or "")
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
        label = T("Check") if self.MODE == "check" else T("Conversion")
        try:
            context.workspace.status_text_set(T('stage2pmx: %s in progress: %s (%d%%) ... Esc to cancel') % (label, msg, pct))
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
            return 0, T("Preparing")
        for line in reversed(tail):
            if "[PROGRESS]" in line:
                rest = line.split("[PROGRESS]", 1)[1].strip()
                parts = rest.split(" ", 1)
                try:
                    return int(parts[0]), (parts[1] if len(parts) > 1 else "")
                except ValueError:
                    continue
        return 0, T("Preparing")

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
            self.report({"ERROR"}, T("Timed out"))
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
        what = T("Check") if check else T("Conversion")
        log_name = T("check_log.txt") if check else T("conversion_log.txt")
        lines = []
        if data is None:
            tail = self._log_tail(60)
            friendly = [ln.split("[stage2pmx][ERROR]", 1)[1].strip() for ln in tail if "[stage2pmx][ERROR]" in ln]
            saved = self._save_log(out_dir, log_name)
            lines.append(T("%s failed.") % what)
            if friendly:
                lines.extend(friendly[-3:])
            if saved:
                lines.append(T("Please send '%s' from the output folder to the author (the open .blend has not been changed).") % log_name)
            else:
                lines.append(T("The open .blend has not been changed. Please send the following log to the author."))
                lines.extend(tail[-8:])
            settings.last_ok = False
            settings.last_summary = T("Failed (please send %s from the output folder to the author)") % log_name
            settings.last_out_dir = out_dir
            self.report({"ERROR"}, T("Failed"))
            _show_popup("\n".join(lines), out_dir, os.path.join(out_dir, log_name) if saved else "")
            return {"CANCELLED"}

        c = data.get("counts", {})
        manual = data.get("manual", [])
        n_man, n_warn = len(manual), len(data.get("warnings", []))
        ok = bool(data.get("ok")) and (check or returncode == 0)
        rep_name = T("check_report.txt") if check else T("conversion_report.txt")
        rep_path = os.path.join(out_dir, rep_name)
        pv = data.get("previews") or {}
        pv_path = pv.get("compare") or ""
        if check:
            lines.append(T("Check finished (the .blend was not changed; no PMX was made)"))
            lines.append(T("Converting would give: vertices %s / materials %s / parts %d / bones %s / morphs %s") % (
                c.get("vertices"), c.get("materials"), len(data.get("parts", [])), c.get("bones"), c.get("morphs")))
        elif ok:
            if n_man:
                lines.append(T("Conversion finished. It loads in MMD, but there are %d item(s) you should fix") % n_man)
            else:
                lines.append(T("Conversion finished. You can load it in MMD as is"))
            for p in data.get("pmx_files", [])[:4]:
                lines.append("PMX: %s" % os.path.basename(p))
            lines.append(T("Vertices %s / materials %s / parts %d / time %.1f s") % (
                c.get("vertices"), c.get("materials"), len(data.get("parts", [])), data.get("elapsed_sec", 0)))
        else:
            lines.append(T("The conversion could not be completed"))
            for m in manual[:2]:
                lines.append(m.split("\n")[0])
        lines.append("")
        if n_man:
            lines.append(T('Items needing manual work: %d') % n_man)
            for m in manual[:3]:
                lines.append(T("  - ") + m.split("\n")[0])
            if n_man > 3:
                lines.append(T("  %d more (see %s)") % (n_man - 3, rep_name))
        if n_warn:
            lines.append(T("Please check: %(n)d -> see 'Please check' in %(name)s") % {"n": n_warn, "name": rep_name})
        if not n_man and not n_warn:
            lines.append(T("Nothing needs manual work or checking"))
        lines.append(T("Report: %s") % rep_name)
        if pv_path:
            lines.append(T("Preview: %s (left: before, right: after)") % os.path.basename(pv_path))
        if check:
            summary = T("%s / likely manual work: %d, to check: %d") % (T("Done") if ok else T("Failure"), n_man, n_warn)
        else:
            summary = T("%s / manual work: %d, to check: %d") % (T("Succeeded") if ok else T("Failure"), n_man, n_warn)
        settings.last_ok, settings.last_out_dir = ok, out_dir
        settings.last_summary = (T("Last check: ") if check else T("Last conversion: ")) + summary
        self.report({"INFO"} if ok else {"ERROR"}, (T("Check complete") if check else T("Conversion complete")) if ok else T("Conversion failed"))
        _show_popup("\n".join(lines), out_dir, rep_path if os.path.isfile(rep_path) else "",
                    pv_path if (pv_path and os.path.isfile(pv_path)) else "")
        return {"FINISHED"} if ok else {"CANCELLED"}


class STAGE2PMX_OT_convert(_RunnerBase, bpy.types.Operator):
    bl_idname = "stage2pmx.convert"
    bl_label = "Convert to PMX"
    bl_description = ("Convert the stage to PMX. Creates <name>.pmx, a textures folder and conversion_report.txt in the output folder. "
                      "The open .blend is not changed. Press Esc to cancel")
    MODE = "convert"


class STAGE2PMX_OT_check(_RunnerBase, bpy.types.Operator):
    bl_idname = "stage2pmx.check"
    bl_label = "Check only"
    bl_description = ("Without making a PMX, look at what a conversion would do and what is likely to need manual work. "
                      "Only creates check_report.txt in the output folder. The .blend is not changed")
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
        i18n.set_language("auto")
        layout = self.layout
        s = context.scene.stage2pmx

        layout.prop(s, "out_dir", text="Output folder")
        if not s.out_dir:
            d = _default_out_dir()
            layout.label(
                text=(T("If empty: '%s' next to the .blend") % os.path.basename(d)) if d
                else T("Save the .blend or choose an output folder above"),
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
            box.label(text="Not sure? Change nothing and press 'Convert to PMX'", icon="INFO")
            box.separator()
            box.label(text="What to include")
            box.prop(s, "include_hidden")
            box.separator()
            box.label(text="Patterns (bake)")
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
                box.label(text="  ↑ Turn on 'Bake materials' to choose these")
            box.separator()
            box.label(text="Move and hide in MMD")
            box.prop(s, "part_bones")
            box.prop(s, "part_morphs")
            box.prop(s, "part_group")
            box.separator()
            box.label(text="Heavy stages")
            box.prop(s, "split")
            r = box.row()
            r.enabled = s.split == "auto"
            r.prop(s, "split_max")
            if s.split != "auto":
                box.label(text="  ↑ Choose 'Split automatically' to set this")
            box.separator()
            box.label(text="Other settings")
            box.prop(s, "scale")
            box.prop(s, "flat_linear")
            box.prop(s, "preview")
            box.prop(s, "model_name")


def _menu_export(self, context):
    self.layout.operator("stage2pmx.convert", text="Stage to PMX (.pmx)  (output follows the \"Stage→PMX\" tab settings)")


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
    # 画面の文章は英語で書き、Blender の表示言語が日本語なら日本語に訳す(辞書は i18n_ja.py)
    try:
        bpy.app.translations.register(__name__, i18n.ui_translation_dict())
    except Exception:  # noqa: BLE001
        pass


def unregister():
    try:
        bpy.app.translations.unregister(__name__)
    except Exception:  # noqa: BLE001
        pass
    try:
        bpy.types.TOPBAR_MT_file_export.remove(_menu_export)
    except Exception:  # noqa: BLE001
        pass
    del bpy.types.Scene.stage2pmx
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
