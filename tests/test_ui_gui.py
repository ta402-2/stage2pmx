# -*- coding: utf-8 -*-
"""
test_ui_gui.py  --  画面付きの Blender で、実際のボタン操作(モーダル: 進み具合・Esc キャンセル・二重起動)を動かすテスト

    "/Applications/Blender.app/Contents/MacOS/Blender" --factory-startup --enable-event-simulate -P tests/test_ui_gui.py -- <作業フォルダ> <scenesフォルダ>

※ 画面(ウィンドウ)が出るので run_tests_v2.sh には入れていない(画面の無い環境では動かない)。
   run_tests_v2.sh --gui で呼べる。結果は <作業フォルダ>/gui_result.json、終了コードは 0=OK / 1=NG。

確かめること:
  A. 「PMXに変換」(プレビュー付き)→ 完了(report.json に run_id・プレビュー3枚・前回の欄が「前回の変換: 成功」)、子プロセス・一時フォルダが残らない
  B. 変換中に Esc → 子プロセスが止まる(3秒以内)・一時フォルダが残らない・出力フォルダに途中の一時ファイルが残らない・成功と表示されない
  C. 変換中にもう一度ボタン → 2本目は起動しない(子プロセスは1本)・最初のは最後まで終わる
  D. プレビューを描いている最中に Esc → プレビューを描く Blender(孫プロセス)も止まる・一時フォルダ(プレビュー用を含む)が残らない
"""

import glob
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_PARENT = os.path.dirname(HERE)
sys.path.insert(0, PKG_PARENT)


def _args():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    if len(rest) < 2:
        raise SystemExit("引数: -- <作業フォルダ> <scenesフォルダ>")
    return os.path.abspath(rest[0]), os.path.abspath(rest[1])


WORK, SCN = _args()
os.makedirs(WORK, exist_ok=True)
T0 = time.time()
RES = {"events": [], "checks": []}


def ev(k, v=None):
    RES["events"].append([round(time.time() - T0, 1), k, v])
    json.dump(RES, open(os.path.join(WORK, "gui_result.json"), "w"), ensure_ascii=False, indent=1)


def check(name, ok, detail=""):
    RES["checks"].append({"name": name, "ok": bool(ok), "detail": str(detail)})
    ev("CHECK " + ("PASS " if ok else "FAIL ") + name, detail)


import stage2pmx  # noqa: E402
stage2pmx.register()


def tmp_dirs():
    return sorted(glob.glob(os.path.join(tempfile.gettempdir(), "stage2pmx_*")))


# pgrep -f のパターン。[s] のように1文字を角括弧で囲むと、このパターン自身を含むコマンド行(起動したシェルなど)にはマッチしない
CHILD_PAT = r"[s]tage2pmx_[A-Za-z0-9_]+/work\.blend"
WORKER_PAT = r"[B]lender.* -P .*[p]review\.py"


def procs(pattern):
    try:
        out = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True).stdout.split()
        return [p for p in out if int(p) != os.getpid()]
    except Exception:  # noqa: BLE001
        return []


def view3d_ctx():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                for r in area.regions:
                    if r.type == "WINDOW":
                        return win, area, r
    return None, None, None


def invoke(op):
    win, area, region = view3d_ctx()
    if win is None:
        ev("no view3d")
        return False
    try:
        with bpy.context.temp_override(window=win, area=area, region=region):
            r = op("INVOKE_DEFAULT")
    except RuntimeError as exc:      # オペレーターが self.report({'ERROR'}) を出すと、Python から呼んだときは例外になる
        state["last_error"] = str(exc)
        ev("invoke raised", str(exc)[:120])
        return True
    state["last_error"] = ""
    ev("invoked", str(r))
    return True


def open_scene(path, out, preview):
    bpy.ops.wm.open_mainfile(filepath=path)
    s = bpy.context.scene.stage2pmx
    s.out_dir = out
    s.preview = preview
    s.last_summary = ""
    ev("opened", os.path.basename(path))


def finish(code):
    ev("DONE", code)
    os._exit(code)


state = {"phase": 0, "t": time.time(), "pre_tmp": tmp_dirs()}
A_OUT, B_OUT, C_OUT, D_OUT = (os.path.join(WORK, n) for n in ("gui_A", "gui_B", "gui_C", "gui_D"))
RS = os.path.join(SCN, "realistic", "realistic_stage.blend")
SS = os.path.join(SCN, "stress", "stress_bake.blend")
if not os.path.isfile(SS):
    SS = RS       # --quick で重いシーンが無いとき


def left_tmp():
    return [d for d in tmp_dirs() if d not in state["pre_tmp"]]


def tick():
    try:
        ph = state["phase"]
        dt = time.time() - state["t"]
        if ph == 0:
            if dt < 2:
                return 0.5
            open_scene(RS, A_OUT, True)
            state.update(phase=1, t=time.time())
            return 1.0
        if ph == 1:
            if not invoke(bpy.ops.stage2pmx.convert):
                finish(1)
            state.update(phase=2, t=time.time())
            return 0.5
        if ph == 2:   # A: 完了待ち
            s = bpy.context.scene.stage2pmx
            if s.last_summary:
                rp = os.path.join(A_OUT, "report.json")
                rep = json.load(open(rp, encoding="utf-8")) if os.path.isfile(rp) else {}
                pv = rep.get("previews", {})
                check("A.summary", s.last_summary.startswith("前回の変換: 成功"), s.last_summary)
                check("A.run_id", bool(rep.get("run_id")), rep.get("run_id"))
                check("A.previews", all(pv.get(k) and os.path.isfile(pv[k]) for k in ("before", "after", "compare")), pv)
                state["A_wait"] = time.time()
                state.update(phase=3, t=time.time())
                return 1.5
            if dt > 120:
                check("A.timeout", False, "120秒で終わらない")
                finish(1)
            return 0.5
        if ph == 3:
            check("A.children_gone", not procs(CHILD_PAT) and not procs(WORKER_PAT), procs(WORKER_PAT))
            check("A.tmp_clean", not left_tmp(), left_tmp())
            open_scene(SS, B_OUT, True)
            state.update(phase=4, t=time.time())
            return 1.0
        if ph == 4:
            invoke(bpy.ops.stage2pmx.convert)
            state.update(phase=5, t=time.time())
            return 0.5
        if ph == 5:   # B: 4秒後に Esc
            if dt < 4:
                return 0.5
            check("B.child_running", bool(procs(CHILD_PAT)), procs(CHILD_PAT))
            win = bpy.context.window_manager.windows[0]
            win.event_simulate(type="ESC", value="PRESS")
            win.event_simulate(type="ESC", value="RELEASE")
            ev("ESC sent")
            state.update(phase=6, t=time.time())
            return 0.5
        if ph == 6:
            if dt < 3:
                return 0.5
            check("B.children_gone", not procs(CHILD_PAT) and not procs(WORKER_PAT), procs(CHILD_PAT))
            check("B.tmp_clean", not left_tmp(), left_tmp())
            leftovers = [f for f in (os.listdir(B_OUT) if os.path.isdir(B_OUT) else []) if ".tmp" in f or f.endswith(".new")]
            check("B.no_partial_files", not leftovers, leftovers)
            check("B.not_success", not bpy.context.scene.stage2pmx.last_summary.startswith("前回の変換: 成功"), bpy.context.scene.stage2pmx.last_summary)
            open_scene(RS, C_OUT, False)
            state.update(phase=7, t=time.time())
            return 1.0
        if ph == 7:   # C: 二重起動
            invoke(bpy.ops.stage2pmx.convert)
            state.update(phase=8, t=time.time())
            return 1.0
        if ph == 8:
            n1 = len(procs(CHILD_PAT))
            invoke(bpy.ops.stage2pmx.convert)
            state.update(phase=9, t=time.time(), n1=n1)
            return 0.7
        if ph == 9:
            n2 = len(procs(CHILD_PAT))
            check("C.single_child", state["n1"] == 1 and n2 == 1, "1本目 %s本 / 2本目を押したあと %s本" % (state["n1"], n2))
            check("C.guard_message", "すでに" in state.get("last_error", ""), state.get("last_error", ""))
            state.update(phase=10, t=time.time())
            return 0.5
        if ph == 10:
            s = bpy.context.scene.stage2pmx
            if s.last_summary:
                check("C.finished", s.last_summary.startswith("前回の変換: 成功"), s.last_summary)
                check("C.tmp_clean", not left_tmp(), left_tmp())
                open_scene(RS, D_OUT, True)
                state.update(phase=11, t=time.time())
                return 1.0
            if dt > 60:
                check("C.timeout", False, "終わらない")
                finish(1)
            return 0.5
        if ph == 11:
            invoke(bpy.ops.stage2pmx.convert)
            state.update(phase=12, t=time.time())
            return 0.3
        if ph == 12:   # D: プレビューを描く Blender が現れたら Esc
            if procs(WORKER_PAT):
                ev("preview worker seen", procs(WORKER_PAT))
                win = bpy.context.window_manager.windows[0]
                win.event_simulate(type="ESC", value="PRESS")
                win.event_simulate(type="ESC", value="RELEASE")
                ev("ESC sent (during preview)")
                state.update(phase=13, t=time.time())
                return 0.5
            if dt > 60 or bpy.context.scene.stage2pmx.last_summary:
                check("D.preview_seen", False, "プレビューの描画中に Esc を送れなかった(速すぎる/遅すぎる)")
                finish(1)
            return 0.1
        if ph == 13:
            if dt < 4:
                return 0.5
            check("D.workers_gone", not procs(WORKER_PAT) and not procs(CHILD_PAT), procs(WORKER_PAT))
            check("D.tmp_clean", not left_tmp(), left_tmp())
            check("D.not_success", not bpy.context.scene.stage2pmx.last_summary.startswith("前回の変換: 成功"), bpy.context.scene.stage2pmx.last_summary)
            finish(0 if all(c["ok"] for c in RES["checks"]) else 1)
    except Exception:  # noqa: BLE001
        ev("EXC", traceback.format_exc())
        finish(1)
    return 0.5


bpy.app.timers.register(tick, first_interval=1.0, persistent=True)
