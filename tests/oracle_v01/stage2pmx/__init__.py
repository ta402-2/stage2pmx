# -*- coding: utf-8 -*-
"""
stage2pmx — MMD用ステージ(.blend)をPMXへほぼ自動変換するBlenderアドオン。

PMXの書き出し自体は MMD Tools (bpy.ops.mmd_tools.export_pmx) に任せ、
その前後の下準備・修正・チェックをこのアドオンが自動化する。
"""

import json
import os
import shutil
import subprocess
import tempfile
import time

import bpy

# サブモジュール同士の依存順に読み込む(cli.py からも stage2pmx.analyze のように使えるようにする)
from . import analyze
from . import materials
from . import mmd_bridge
from . import convert
from . import report


bl_info = {
    "name": "Stage to PMX",
    "author": "stage2pmx contributors",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "3Dビュー > サイドバー > Stage→PMX",
    "description": "MMD用ステージ(.blend)をPMXへほぼ自動変換します",
    "category": "Import-Export",
}


# ---------------------------------------------------------------------------
# 設定(シーンに保存)
# ---------------------------------------------------------------------------

class STAGE2PMX_Settings(bpy.types.PropertyGroup):
    out_dir: bpy.props.StringProperty(
        name="出力フォルダ",
        description="PMX・画像・レポートの書き出し先",
        subtype="DIR_PATH",
        default="",
    )
    include_hidden: bpy.props.BoolProperty(
        name="隠したオブジェクトも含める",
        description="目のアイコン/モニタのアイコンで非表示にしたオブジェクトも変換対象に含める",
        default=False,
    )
    bake_textures: bpy.props.BoolProperty(
        name="模様をベイクする(画像に焼き込む)",
        description=(
            "模様が複雑なマテリアル(画像を使わず数値だけで色や柄を作っているもの)を"
            "1枚の画像に変換(ベイク)します。オンのままで通常は問題ありませんが、"
            "対象が多いと変換に時間がかかることがあります。"
            "オフにすると柄は省略され単色になります"
        ),
        default=True,
    )
    bake_size: bpy.props.IntProperty(
        name="ベイクの解像度",
        description="ベイクする画像の一辺のピクセル数(大きいほど精細ですが時間がかかります)",
        default=1024,
        min=64,
        max=8192,
    )
    part_bones: bpy.props.BoolProperty(
        name="パーツごとにボーンを作る",
        description=(
            "元の一番上の親オブジェクトごとに1本の骨(ボーン)を作り、そのパーツ全体を"
            "その骨だけに100%固定します(なめらかに曲がる変形はしません。"
            "扉やカーテンなど「そのパーツごと動かしたい」部分に向いています)"
        ),
        default=False,
    )
    scale: bpy.props.FloatProperty(
        name="スケール",
        description="PMX書き出し時のスケール(MMD Toolsのエクスポート設定と同じ意味です)",
        default=12.5,
        min=0.001,
    )


# ---------------------------------------------------------------------------
# 結果ポップアップ
# ---------------------------------------------------------------------------

class STAGE2PMX_OT_show_popup(bpy.types.Operator):
    bl_idname = "stage2pmx.show_popup"
    bl_label = "stage2pmx"
    bl_options = {"INTERNAL"}

    message: bpy.props.StringProperty(default="")

    def execute(self, context):
        return {"FINISHED"}

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=520)

    def draw(self, context):
        layout = self.layout
        for line in self.message.split("\n")[:80]:
            layout.label(text=line if line else " ")


def _show_popup(message):
    bpy.ops.stage2pmx.show_popup("INVOKE_DEFAULT", message=message)


# ---------------------------------------------------------------------------
# チェックだけする(読み取り専用)
# ---------------------------------------------------------------------------

class STAGE2PMX_OT_check(bpy.types.Operator):
    bl_idname = "stage2pmx.check"
    bl_label = "チェックだけする"
    bl_description = "変更を加えずに診断し、結果をポップアップと出力フォルダのレポートに表示します"

    def execute(self, context):
        settings = context.scene.stage2pmx
        out_dir = bpy.path.abspath(settings.out_dir) if settings.out_dir else ""
        if not out_dir:
            self.report({"ERROR"}, "出力フォルダを指定してください")
            return {"CANCELLED"}

        options = {
            "include_hidden": settings.include_hidden,
            "bake_textures": settings.bake_textures,
            "bake_size": settings.bake_size,
            "part_bones": settings.part_bones,
            "scale": settings.scale,
        }
        diag = analyze.diagnose_scene(context, include_hidden=settings.include_hidden)
        txt_path, _json_path = report.save_check_report(out_dir, diag, options)

        msg_lines = [
            f"対象オブジェクト数: {len(diag['classification']['targets'])}",
            f"頂点数(概算): {diag['vertex_estimate']}",
            f"マテリアル数: {len(diag['materials'])}",
            "",
            f"レポート: {txt_path}",
        ]
        self.report({"INFO"}, f"診断レポートを書き出しました: {txt_path}")
        _show_popup("\n".join(msg_lines))
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# PMXに変換(コピー上で処理。開いているファイルは変更しない)
# ---------------------------------------------------------------------------

_CONVERT_TIMEOUT_SEC = 1800


def _popen_kwargs_for_platform():
    """Windowsで、GUIのBlenderからコンソールアプリ(blender.exe)の子プロセスを
    起動した際に黒いコンソール窓が一瞬開くことがあるのを避ける。
    hasattrで分岐しているので、macOS/Linux(CREATE_NO_WINDOWが無い)では
    そのまま無視される。"""
    kwargs = {}
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kwargs


class STAGE2PMX_OT_convert(bpy.types.Operator):
    bl_idname = "stage2pmx.convert"
    bl_label = "PMXに変換"
    bl_description = "開いているファイルは変更せず、一時コピーの上でPMXへ変換します"

    # モーダル実行中に使う内部状態(bpy.propsではない、普通のPythonインスタンス属性)
    _timer = None
    _proc = None
    _log_fp = None
    _log_path = None
    _tmp_dir = None
    _out_dir = None
    _report_json = None
    _t0 = None

    def execute(self, context):
        settings = context.scene.stage2pmx
        out_dir = bpy.path.abspath(settings.out_dir) if settings.out_dir else ""
        if not out_dir:
            self.report({"ERROR"}, "出力フォルダを指定してください")
            return {"CANCELLED"}
        if not bpy.data.filepath:
            self.report(
                {"ERROR"},
                "先にこの.blendファイルを一度保存してください(相対パスの画像を正しく引き継ぐために必要です)",
            )
            return {"CANCELLED"}

        # MMD Toolsが無いまま子プロセスを起動すると、ログの末尾に開発者向けの
        # 英語混じりのメッセージが埋もれて出るだけで初心者には分かりにくい。
        # 子プロセスを起動する前に、ここで分かりやすく案内する。
        # (S2P_MMD_TOOLS_PATH を使う開発時は、親プロセス側にMMD Toolsが入って
        #  いなくても子プロセス側で読み込むので、このチェックはスキップする)
        dev_path = os.environ.get("S2P_MMD_TOOLS_PATH")
        if not dev_path and not mmd_bridge.addon_installed_in_preferences():
            self.report({"ERROR"}, "MMD Tools が見つかりません")
            _show_popup(
                "MMD Toolsアドオンが見つかりませんでした。PMXの書き出し自体はMMD Toolsが"
                "行うため、先に次の手順でインストール・有効化してください。\n"
                "①Blender上部メニューの「編集」→「プリファレンス」を開く\n"
                "②左側の「アドオン」(Blenderのバージョンによっては「機能拡張」)タブを開く\n"
                "③検索欄で「MMD Tools」を探してインストールし、チェックを入れて有効化する\n"
                "有効化できたら、もう一度「PMXに変換」を押してください。"
            )
            return {"CANCELLED"}

        os.makedirs(out_dir, exist_ok=True)

        # PMX名・MMDモデル名は「元のファイル名」から決める。
        # (一時コピーのファイル名"work.blend"がそのまま使われてしまうと、
        #  PMXが"work.pmx"という紛らわしい名前になってしまうため)
        model_name = os.path.splitext(os.path.basename(bpy.data.filepath))[0] or "Stage"

        tmp_dir = tempfile.mkdtemp(prefix="stage2pmx_")
        tmp_blend = os.path.join(tmp_dir, "work.blend")
        try:
            # relative_remap=True (既定) により、コピー先が別フォルダでも
            # 相対パス画像は元ファイルと同じ実体を指し続ける。
            bpy.ops.wm.save_as_mainfile(filepath=tmp_blend, copy=True, relative_remap=True)
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self.report({"ERROR"}, f"作業用コピーの保存に失敗しました: {exc}")
            return {"CANCELLED"}

        cli_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cli.py")
        cmd = [bpy.app.binary_path, "-b", tmp_blend]
        if os.environ.get("S2P_CHILD_FACTORY_STARTUP") == "1":
            # テスト専用のフラグ。通常のUI操作では付けない(利用者が有効化している
            # 他のアドオン等をそのまま引き継がせたいため)。テストでは逆に、
            # 利用者のBlender設定に依存させないためにこれを使う。
            cmd.append("--factory-startup")
        cmd += [
            # Pythonスクリプト内で未処理の例外が発生した場合、Blenderの終了コードを
            # 0ではなく1にする。これが無いと、変換が例外で失敗していても
            # (returncode==0のままなので)呼び出し側が「成功」と誤判定してしまう。
            "--python-exit-code", "1",
            "-P", cli_path,
            "--",
            "--out", out_dir,
            "--scale", str(settings.scale),
            "--bake-size", str(settings.bake_size),
            "--model-name", model_name,
        ]
        if settings.include_hidden:
            cmd.append("--include-hidden")
        if not settings.bake_textures:
            cmd.append("--no-bake")
        if settings.part_bones:
            cmd.append("--part-bones")

        env = os.environ.copy()  # S2P_MMD_TOOLS_PATH はそのまま引き継がれる

        # 変換の成否は(終了コードに加えて)report.jsonの有無でも判定する。
        # 直前に実行した「チェックだけする」や、もっと古い変換のreport.jsonが
        # 残っていると、今回MMD Toolsの有効化などで失敗してPMXが1つも
        # 作られなかった場合でも、古いレポートを読んで「成功した」と
        # 誤判定してしまうため、実行前に必ず消しておく。
        report_json = os.path.join(out_dir, "report.json")
        if os.path.isfile(report_json):
            try:
                os.remove(report_json)
            except OSError:
                pass

        # 子プロセスの出力はパイプではなくファイルへ直接書き出す。パイプのまま
        # (「PMXに変換」の)子プロセスの出力を溜め込むと、ベイク等で大量に出力が
        # あった場合にOS側のパイプバッファが一杯になり、誰も読み出していないと
        # 子プロセスが書き込みで止まってしまう(デッドロック)おそれがあるため。
        log_path = os.path.join(tmp_dir, "convert_log.txt")
        try:
            log_fp = open(log_path, "wb")
        except OSError as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self.report({"ERROR"}, f"ログファイルの作成に失敗しました: {exc}")
            return {"CANCELLED"}

        try:
            proc = subprocess.Popen(
                cmd,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                env=env,
                **_popen_kwargs_for_platform(),
            )
        except Exception as exc:  # noqa: BLE001
            log_fp.close()
            shutil.rmtree(tmp_dir, ignore_errors=True)
            self.report({"ERROR"}, f"変換プロセスの起動に失敗しました: {exc}")
            return {"CANCELLED"}

        self._proc = proc
        self._log_fp = log_fp
        self._log_path = log_path
        self._tmp_dir = tmp_dir
        self._out_dir = out_dir
        self._report_json = report_json
        self._t0 = time.time()

        # バックグラウンド実行(コマンドライン・自動テスト等)にはウィンドウが無く、
        # モーダルオペレーターのタイマーはイベントループが回らないので動かない。
        # この場合は従来どおり同期的に完了を待つ。
        if bpy.app.background or context.window is None:
            return self._wait_and_finish(context)

        context.window_manager.modal_handler_add(self)
        self._timer = context.window_manager.event_timer_add(0.5, window=context.window)
        try:
            context.workspace.status_text_set("stage2pmx: 変換中... (Escキーでキャンセルできます)")
        except Exception:  # noqa: BLE001
            pass
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            self._terminate_proc()
            self._close_log()
            self._cleanup(context)
            self.report({"WARNING"}, "変換をキャンセルしました")
            _show_popup(
                "変換をキャンセルしました。出力フォルダに中途半端なファイルが"
                "残っている場合がありますので、必要であれば削除してください。"
            )
            return {"CANCELLED"}

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        if self._proc.poll() is None:
            elapsed = time.time() - self._t0
            if elapsed > _CONVERT_TIMEOUT_SEC:
                self._terminate_proc()
                self._close_log()
                self._cleanup(context)
                self.report({"ERROR"}, "変換がタイムアウトしました")
                _show_popup(self._timeout_message())
                return {"CANCELLED"}
            try:
                context.workspace.status_text_set(
                    f"stage2pmx: 変換中...({elapsed:.0f}秒経過。Escキーでキャンセルできます)"
                )
            except Exception:  # noqa: BLE001
                pass
            return {"PASS_THROUGH"}

        self._close_log()
        returncode = self._proc.returncode
        result = self._report_result(returncode)
        self._cleanup(context)
        return result

    def cancel(self, context):
        # Blenderがウィンドウを閉じる等でモーダルを強制キャンセルした場合の後始末。
        self._terminate_proc()
        self._close_log()
        self._cleanup(context)

    # -- 内部ヘルパー --------------------------------------------------

    def _timeout_message(self):
        return (
            "変換が30分を超えたためタイムアウトしました。\n"
            "対処方法: サイドバーの「ベイクの解像度」を下げる、または"
            "「模様をベイクする(画像に焼き込む)」のチェックを外してから、"
            "もう一度試してください。"
        )

    def _terminate_proc(self):
        if self._proc is None:
            return
        try:
            self._proc.terminate()
        except Exception:  # noqa: BLE001
            pass

    def _close_log(self):
        if self._log_fp is None:
            return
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
        except Exception:  # noqa: BLE001
            pass
        if self._tmp_dir:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _wait_and_finish(self, context):
        try:
            self._proc.wait(timeout=_CONVERT_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            self._terminate_proc()
            self._close_log()
            self.report({"ERROR"}, "変換がタイムアウトしました")
            _show_popup(self._timeout_message())
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            return {"CANCELLED"}
        self._close_log()
        result = self._report_result(self._proc.returncode)
        shutil.rmtree(self._tmp_dir, ignore_errors=True)
        return result

    def _read_log_tail(self, n=40):
        try:
            with open(self._log_path, "r", encoding="utf-8", errors="replace") as f:
                lines = f.read().strip().splitlines()
            return lines[-n:]
        except OSError:
            return []

    def _report_result(self, returncode):
        out_dir = self._out_dir
        report_json = self._report_json
        data = None
        if os.path.isfile(report_json):
            try:
                with open(report_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                data = None
        pmx_path = data.get("pmx_path") if data else ""
        pmx_ok = bool(data) and bool(pmx_path) and os.path.isfile(pmx_path)

        msg_lines = []
        if returncode == 0 and pmx_ok:
            unfixable_n = len(data.get("unfixable") or [])
            warn_n = len(data.get("warnings") or [])
            msg_lines.append("変換は完了し、PMXファイルができました")
            if unfixable_n or warn_n:
                msg_lines.append("(一部、人の目での確認をおすすめする点があります)")
            msg_lines.append(f"PMX: {pmx_path}")
            msg_lines.append(
                f"頂点数 {data.get('vertex_count')} / 材質数 {data.get('material_count')} / "
                f"所要時間 {data.get('elapsed', 0):.1f}秒"
            )
            msg_lines.append("")
            msg_lines.append("※できあがったPMXはそのままMMDで使えます。")
            if unfixable_n:
                msg_lines.append(
                    f"・手動での対応をおすすめする項目: {unfixable_n}件 → レポートの「直せなかったこと」を参照"
                )
            if warn_n:
                msg_lines.append(
                    f"・念のため確認をおすすめする項目: {warn_n}件 → レポートの「要確認」を参照"
                )
            msg_lines.append("")
            msg_lines.append(f"詳細レポート: {os.path.join(out_dir, '変換レポート.txt')}")
            self.report({"INFO"}, "変換が完了しました")
            status = {"FINISHED"}
        else:
            if data is not None:
                msg_lines.append("変換を完了できませんでした。")
                reasons = data.get("unfixable") or []
                if reasons:
                    msg_lines.append(reasons[0].split("\n")[0])
                msg_lines.append("")
                msg_lines.append(f"詳細レポート: {os.path.join(out_dir, '変換レポート.txt')}")
            else:
                msg_lines.append("変換に失敗しました。下記のログを確認してください。")
                msg_lines.extend(self._read_log_tail(40))
            self.report({"ERROR"}, "変換に失敗しました")
            status = {"CANCELLED"}

        _show_popup("\n".join(msg_lines))
        return status


# ---------------------------------------------------------------------------
# サイドバーパネル
# ---------------------------------------------------------------------------

class STAGE2PMX_PT_panel(bpy.types.Panel):
    bl_label = "Stage → PMX"
    bl_idname = "STAGE2PMX_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Stage→PMX"

    def draw(self, context):
        layout = self.layout
        s = context.scene.stage2pmx

        layout.prop(s, "out_dir")

        box = layout.box()
        box.label(text="オプション")
        box.prop(s, "include_hidden")
        box.prop(s, "bake_textures")
        row = box.row()
        row.enabled = s.bake_textures
        row.prop(s, "bake_size")
        box.prop(s, "part_bones")
        box.prop(s, "scale")

        layout.separator()
        layout.operator("stage2pmx.check", icon="VIEWZOOM")
        layout.operator("stage2pmx.convert", icon="EXPORT")


# ---------------------------------------------------------------------------
# 登録
# ---------------------------------------------------------------------------

classes = (
    STAGE2PMX_Settings,
    STAGE2PMX_OT_show_popup,
    STAGE2PMX_OT_check,
    STAGE2PMX_OT_convert,
    STAGE2PMX_PT_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.stage2pmx = bpy.props.PointerProperty(type=STAGE2PMX_Settings)


def unregister():
    del bpy.types.Scene.stage2pmx
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
