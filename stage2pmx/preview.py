# -*- coding: utf-8 -*-
"""
preview.py
----------
変換の最後に、「変換前(元のシーン)」と「変換後(書き出した PMX を読み直して組み立てたもの)」を、
同じカメラ・同じ光で描いた画像を、出力フォルダに保存する。

    プレビュー_変換前.png   Blender の見た目(元のシーン。変換に入れなかったもの・ライト・元のカメラは外す)
    (視点: シーンにカメラがあって、PMX の頂点の一定以上がそのカメラに写るときは、そのカメラの視点。
     無い・ほとんど写らないときは、ステージ全体が入る斜め上からの視点)
    プレビュー_変換後.png   PMX の見た目(PMX を pmx_reader で読み、Blender のメッシュと簡単な材質に組み直したもの)
    プレビュー_比較.png     左右に並べたもの(左が変換前、右が変換後)

大事な約束: 失敗しても変換は成功のまま。レポートに一言出すだけ。時間も掛けすぎない。
  - 描画は別プロセスの Blender(この .py をスクリプトとして実行)で行う。GPU が無い・描画が固まる・落ちる環境でも、
    変換本体(PMX の書き出し・レポート)は巻き込まれない。時間切れ(既定 120 秒)で打ち切る。
  - まず EEVEE(速く、材質の見た目が出る)で描き、だめなら Workbench に切り替えて、もう一度試す。
    変換前と変換後は、必ず同じエンジンで描く(比べられるように)。
  - 開いている .blend は触らない(子プロセスが一時コピーを読むだけ。保存もしない)。

環境変数(テスト・調整用。ふつうは触らない):
    S2P_PREVIEW_TIMEOUT_SEC     全体の時間の上限(秒。既定 120)
    S2P_PREVIEW_ENGINES         試すエンジンの順番(既定 "EEVEE,WORKBENCH")
    S2P_PREVIEW_MAX_VERTICES    これを超える頂点のステージはプレビューを省く(既定 400万)

使い方:
    make_previews(context, out_dir, result, opts, log=print) -> {"before","after","compare","engine"}   (cli.py が呼ぶ)
    remove_previews(out_dir)                                                                             (古い画像を消す)
    blender -b <file.blend> --factory-startup -P preview.py -- --pmx a.pmx --out-dir DIR [...]          (描画の子プロセス)
"""

import argparse
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

WIDTH, HEIGHT = 960, 540
DEFAULT_TIMEOUT_SEC = 120.0          # 全体の上限(環境変数 S2P_PREVIEW_TIMEOUT_SEC で変えられる)
MAX_VERTICES = 4_000_000             # これを超える巨大なステージは、描く側のメモリが心配なのでプレビューを省く(環境変数 S2P_PREVIEW_MAX_VERTICES)
EEVEE_SHARE = 0.65                   # EEVEE に使ってよい割合。残りは Workbench のやり直しに取っておく

_THIS = os.path.abspath(__file__)
_PKG_DIR = os.path.dirname(_THIS)


class PreviewError(RuntimeError):
    pass


# 翻訳関数(描画の子プロセス用)。_worker がパッケージを読んだあと i18n.T に差し替える。
# 親側の関数は、それぞれの中で from .i18n import T する。
T = lambda s: s  # noqa: E731


# ===========================================================================
# 親(変換を行っているプロセス)側
# ===========================================================================

def preview_files():
    """出力フォルダに置くプレビュー画像のファイル名。言語が決まったあとに呼ぶ。"""
    from .i18n import T
    return {
        "before": T("preview_before.png"),
        "after": T("preview_after.png"),
        "compare": T("preview_compare.png"),
    }


def remove_previews(out_dir):
    """前回のプレビュー画像を消す(今回の結果と食い違う画像が残らないように)。前回と言語が違っても残らないよう、英語名と日本語名の両方を消す。"""
    from .i18n_ja import JA
    names = set()
    for en in ("preview_before.png", "preview_after.png", "preview_compare.png"):
        names.add(en)
        names.add(JA.get(en, en))
    for name in names:
        p = os.path.join(out_dir, name)
        if os.path.isfile(p):
            try:
                os.remove(p)
            except OSError:
                pass


def _popen_kwargs():
    kw = {}
    if hasattr(subprocess, "CREATE_NO_WINDOW"):   # Windows: 黒いコンソール窓を出さない
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kw


def _run_worker(engine, timeout, blend, pmx_files, tmp, opts, log):
    """描画の子プロセスを1回走らせる。戻り値 (成功したか, 説明, 結果の dict)。"""
    import bpy
    from .i18n import T
    cmd = [bpy.app.binary_path, "-b", blend, "--factory-startup", "--python-use-system-env", "--python-exit-code", "1", "-P", _THIS, "--",
           "--out-dir", tmp, "--engine", engine, "--scale", repr(float(opts.scale)), "--timeout", str(int(max(5, timeout)))]
    for p in pmx_files:
        cmd += ["--pmx", p]
    if opts.include_hidden:
        cmd.append("--include-hidden")
    from .i18n import language
    cmd += ["--lang", language()]
    result_json = os.path.join(tmp, "result_%s.json" % engine)
    log_path = os.path.join(tmp, "worker_%s.log" % engine)
    from .util import child_env
    env = child_env(_PKG_DIR)
    cmd += ["--result", result_json]
    t0 = time.time()
    try:
        with open(log_path, "wb") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, **_popen_kwargs())
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=10)
                except Exception:  # noqa: BLE001
                    pass
                return False, T("timed out (%d s)") % int(timeout), None
    except OSError as exc:
        return False, T("Could not start Blender for rendering: %s") % exc, None
    data = None
    if os.path.isfile(result_json):
        try:
            with open(result_json, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            data = None
    if proc.returncode == 0 and data and data.get("ok"):
        log(T("Preview: rendered with %s (%.1f s)") % (engine, time.time() - t0))
        return True, "", data
    why = (data or {}).get("error") or (T("Blender for rendering exited abnormally (exit code %s)") % proc.returncode)
    return False, str(why).splitlines()[0][:200], data


def make_previews(context, out_dir, result, opts, log=None):
    """変換前後のプレビュー画像を out_dir に作る。戻り値 {"before","after","compare","engine"}(画像のパス)。
    失敗したら PreviewError を投げる(呼び出し側が「作れなかった」とレポートに一言出す。変換自体は成功のまま)。"""
    import bpy
    from .i18n import T
    log = log or (lambda m: None)
    pmx_files = [p for p in result.get("pmx_files", []) if os.path.isfile(p)]
    if not pmx_files:
        raise PreviewError(T("there is no PMX"))
    try:
        max_v = int(os.environ.get("S2P_PREVIEW_MAX_VERTICES", MAX_VERTICES))
    except ValueError:
        max_v = MAX_VERTICES
    n_v = int((result.get("counts") or {}).get("vertices", 0))
    if n_v > max_v:
        raise PreviewError(T("Preview images were skipped because the vertex count is very large (%d)") % n_v)
    blend = bpy.data.filepath
    if not blend or not os.path.isfile(blend):
        raise PreviewError(T("the location of the original .blend is unknown"))
    try:
        total = float(os.environ.get("S2P_PREVIEW_TIMEOUT_SEC", DEFAULT_TIMEOUT_SEC))
    except ValueError:
        total = DEFAULT_TIMEOUT_SEC
    deadline = time.time() + total
    # 試すエンジンの順番(テスト用に環境変数 S2P_PREVIEW_ENGINES で変えられる。例: "BOGUS,WORKBENCH" で最初の失敗→やり直しを確かめる)
    engines = [e.strip() for e in os.environ.get("S2P_PREVIEW_ENGINES", "EEVEE,WORKBENCH").split(",") if e.strip()] or ["EEVEE", "WORKBENCH"]
    # 画面から実行したときは、作業用コピー(.blend)がある一時フォルダ(stage2pmx_*)の中に作る。
    # 途中で中止(Esc)されて後始末が走らなくても、画面側がその一時フォルダごと消してくれる
    blend_dir = os.path.dirname(os.path.abspath(blend))
    if os.path.basename(blend_dir).startswith("stage2pmx_"):
        tmp = tempfile.mkdtemp(prefix="preview_", dir=blend_dir)
    else:
        tmp = tempfile.mkdtemp(prefix="stage2pmx_prev_")
    problems = []
    try:
        for k, engine in enumerate(engines):
            remaining = deadline - time.time()
            if remaining < 0.2:
                problems.append(T("%s: timed out") % engine)
                break
            budget = remaining * EEVEE_SHARE if k < len(engines) - 1 else remaining
            ok, why, data = _run_worker(engine, budget, blend, pmx_files, tmp, opts, log)
            if not ok:
                problems.append("%s: %s" % (engine, why))
                log(T("Preview: could not render with %s (%s)") % (engine, why))
                continue
            out = {}
            try:
                for key, final in preview_files().items():
                    src = (data.get("files") or {}).get(key)
                    if not src or not os.path.isfile(src):
                        raise PreviewError(T("the rendered image was not found (%s)") % key)
                    dst = os.path.join(out_dir, final)
                    try:
                        os.replace(src, dst)
                    except OSError:
                        shutil.move(src, dst)
                    out[key] = dst
            except Exception:
                remove_previews(out_dir)          # 中途半端に1〜2枚だけ残さない
                raise
            out["engine"] = data.get("engine", engine)
            out["view"] = data.get("view", "overview")
            return out
        raise PreviewError(T(", ").join(problems) or T("unknown cause"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ===========================================================================
# カメラの位置を決める(bpy に依存しない純粋な計算。単体でテストできる)
# ===========================================================================

LENS_MM = 40.0
SENSOR_MM = 36.0
AZIMUTH_DEG = 35.0      # 正面(-Y 側)から右(+X 側)へ振る角度
ELEVATION_DEG = 28.0    # 見下ろす角度
FIT_MARGIN = 0.94       # 画面の端から少し余白を残す


def frame_camera(points, aspect=WIDTH / float(HEIGHT), lens=LENS_MM, sensor=SENSOR_MM,
                 azimuth=AZIMUTH_DEG, elevation=ELEVATION_DEG, margin=FIT_MARGIN):
    """点(Blender のワールド座標 (N,3))が全部画面に入る、斜め上からのカメラを計算する。
    戻り値 dict: location, forward, right, up (どれも長さ3のタプル), distance, near, far, target"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        pts = np.zeros((1, 3))
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    c0 = (lo + hi) / 2.0
    # 点が多すぎるときは間引く。端の点(最も外にある点)は落とさないよう、いくつかの方向の最大・最小を必ず残す
    if len(pts) > 80000:
        dirs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
                         [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]], dtype=np.float64)
        proj = pts @ dirs.T
        keep = np.unique(np.concatenate([proj.argmax(axis=0), proj.argmin(axis=0)]))
        rng = np.random.RandomState(12345)
        pick = rng.choice(len(pts), 80000, replace=False)
        pts = np.concatenate([pts[keep], pts[pick]])
    rel = pts - c0
    az, el = math.radians(azimuth), math.radians(elevation)
    d = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])   # 対象からカメラへ向かう向き
    f = -d
    r = np.cross(f, np.array([0.0, 0.0, 1.0]))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    x, y, z = rel @ r, rel @ u, rel @ f
    tw = (sensor / 2.0) / lens                 # 画面の横の半分の tan
    th = tw / aspect                           # 縦の半分の tan

    def feasible(dist):
        depth = dist + z
        if depth.min() <= 1e-6:
            return None
        sx_lo, sx_hi = (x - tw * margin * depth).max(), (x + tw * margin * depth).min()
        sy_lo, sy_hi = (y - th * margin * depth).max(), (y + th * margin * depth).min()
        if sx_lo <= sx_hi and sy_lo <= sy_hi:
            return (sx_lo + sx_hi) / 2.0, (sy_lo + sy_hi) / 2.0
        return None

    radius = max(float(np.linalg.norm(hi - lo)) / 2.0, 1e-3)
    hi_d = radius * 2.0
    for _ in range(80):
        if feasible(hi_d) is not None:
            break
        hi_d *= 2.0
    lo_d = 0.0
    for _ in range(50):
        mid = (lo_d + hi_d) / 2.0
        if feasible(mid) is not None:
            hi_d = mid
        else:
            lo_d = mid
    dist = hi_d
    sx, sy = feasible(dist) or (0.0, 0.0)
    target = c0 + r * sx + u * sy
    loc = target - f * dist
    min_depth = float((dist + z).min())
    return {
        "location": tuple(float(v) for v in loc), "forward": tuple(float(v) for v in f),
        "right": tuple(float(v) for v in r), "up": tuple(float(v) for v in u),
        "distance": float(dist), "target": tuple(float(v) for v in target),
        "near": max(1e-3, 0.4 * min_depth), "far": (dist + float(z.max())) * 1.6 + radius,
        "lens": lens, "sensor": sensor, "tw": tw, "th": th,
    }


def project_extent(points, cam):
    """frame_camera の結果で点を画面に写したときの (x最小, x最大, y最小, y最大)。-1〜1 が画面の端。テスト用。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3) - np.array(cam["location"])
    f, r, u = np.array(cam["forward"]), np.array(cam["right"]), np.array(cam["up"])
    depth = pts @ f
    nx = (pts @ r) / depth / cam["tw"]
    ny = (pts @ u) / depth / cam["th"]
    return float(nx.min()), float(nx.max()), float(ny.min()), float(ny.max())


# ===========================================================================
# シーンのカメラを使う(あれば)
# ===========================================================================

CAMERA_MIN_COVERAGE = 0.25      # PMX の頂点のうち、シーンのカメラに写るものがこれ未満なら、全体を写す視点に切り替える


def camera_coverage(points, matrix_world, half_tan, ortho_half=None, near=0.0):
    """点(Blender のワールド座標 (N,3))のうち、カメラの画面に入る割合(0〜1)。
    matrix_world: カメラの 4x4 ワールド行列(行列の並びは行ごと)。half_tan=(横の半分の tan, 縦の半分の tan)。
    ortho_half: 平行投影のとき (横の半分, 縦の半分) のワールドでの大きさ。"""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        return 0.0
    if len(pts) > 40000:
        pts = pts[np.random.RandomState(1).choice(len(pts), 40000, replace=False)]
    m = np.asarray(matrix_world, dtype=np.float64).reshape(4, 4)
    rot = m[:3, :3]
    # 回転の部分だけを使う(カメラに大きさが付いていても写り方は変わらない)
    r = rot / np.maximum(np.linalg.norm(rot, axis=0, keepdims=True), 1e-12)
    cam_space = (pts - m[:3, 3]) @ r            # 列 = カメラの x(右) y(上) z(後ろ向き)
    depth = -cam_space[:, 2]
    if ortho_half is not None:
        ok = (depth > near) & (np.abs(cam_space[:, 0]) <= ortho_half[0]) & (np.abs(cam_space[:, 1]) <= ortho_half[1])
    else:
        d = np.maximum(depth, 1e-9)
        ok = (depth > max(near, 1e-6)) & (np.abs(cam_space[:, 0] / d) <= half_tan[0]) & (np.abs(cam_space[:, 1] / d) <= half_tan[1])
    return float(ok.mean())


def _scene_camera_view(scene, points):
    """シーンのカメラで、PMX の頂点が十分に写るなら、そのカメラの情報(dict)を返す。使えなければ None。"""
    import bpy
    cob = scene.camera
    if cob is None or cob.type != "CAMERA" or cob.data is None:
        return None
    cd = cob.data
    if cd.type == "PANO":
        return None
    r = scene.render
    px = max(1.0, r.resolution_x * r.resolution_percentage / 100.0)
    py = max(1.0, r.resolution_y * r.resolution_percentage / 100.0)
    aspect = (px * max(1e-3, r.pixel_aspect_x)) / (py * max(1e-3, r.pixel_aspect_y))
    if aspect >= 1.0:
        res = (WIDTH, int(max(160, min(1080, round(WIDTH / aspect)))))
    else:
        res = (int(max(160, round(HEIGHT * aspect))), HEIGHT)
    fit = cd.sensor_fit
    if fit == "AUTO":
        fit = "HORIZONTAL" if aspect >= 1.0 else "VERTICAL"
    mw = np.array([list(row) for row in cob.matrix_world], dtype=np.float64)
    if cd.type == "ORTHO":
        half_w = cd.ortho_scale / 2.0 if aspect >= 1.0 else cd.ortho_scale / 2.0 * aspect
        ortho_half = (half_w, half_w / aspect)
        half_tan = None
    else:
        if fit == "HORIZONTAL":
            tw = (cd.sensor_width / 2.0) / cd.lens
            th = tw / aspect
        else:
            sensor = cd.sensor_height if cd.sensor_fit == "VERTICAL" else cd.sensor_width
            th = (sensor / 2.0) / cd.lens
            tw = th * aspect
        half_tan, ortho_half = (tw, th), None
    cov = camera_coverage(points, mw, half_tan, ortho_half, near=float(cd.clip_start))
    if cov < CAMERA_MIN_COVERAGE:
        _log(T("Scene camera '%s' sees only %.0f%% of the PMX vertices, so a view of the whole stage is used") % (cob.name, cov * 100))
        return None
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    far_need = float(np.linalg.norm(pts - mw[:3, 3], axis=1).max()) * 1.2 if len(pts) else 0.0
    _log(T("Rendering from scene camera '%s' (%.0f%% of the PMX vertices are visible)") % (cob.name, cov * 100))
    return {"src": cob, "name": cob.name, "res": res, "coverage": cov, "far_need": far_need}


# ===========================================================================
# ラベルつきの比較画像(PIL が無いので、小さなビットマップフォントで書く)
# ===========================================================================

_FONT = {
    "A": [".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"],
    "B": ["####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."],
    "D": ["####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."],
    "E": ["#####", "#....", "#....", "####.", "#....", "#....", "#####"],
    "F": ["#####", "#....", "#....", "####.", "#....", "#....", "#...."],
    "L": ["#....", "#....", "#....", "#....", "#....", "#....", "#####"],
    "M": ["#...#", "##.##", "#.#.#", "#.#.#", "#...#", "#...#", "#...#"],
    "N": ["#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"],
    "O": [".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."],
    "P": ["####.", "#...#", "#...#", "####.", "#....", "#....", "#...."],
    "R": ["####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"],
    "T": ["#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."],
    "X": ["#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"],
    "(": ["...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."],
    ")": [".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."],
    " ": ["....."] * 7,
}


def draw_text(canvas, text, x, y, scale, color):
    """canvas(行が上から下、(H,W,4))に、ビットマップフォントで text を書く。"""
    cx = x
    for ch in text.upper():
        g = _FONT.get(ch, _FONT[" "])
        for ry, row in enumerate(g):
            for rx, c in enumerate(row):
                if c == "#":
                    y0, x0 = y + ry * scale, cx + rx * scale
                    canvas[y0:y0 + scale, x0:x0 + scale, :3] = color
        cx += 6 * scale
    return cx - x


def compose_compare(before, after, label_a="BEFORE (BLENDER)", label_b="AFTER (PMX)"):
    """before/after: (H,W,4) float32(行は下から上=Blender の画素の並び)。戻り値は同じ並びの (H', W', 4)。"""
    h, w = before.shape[:2]
    gap, bar, scale = 6, 40, 3
    top_down_a, top_down_b = before[::-1], after[::-1]
    W = w * 2 + gap
    canvas = np.empty((h + bar, W, 4), dtype=np.float32)
    canvas[:, :, :3] = 0.10
    canvas[:, :, 3] = 1.0
    canvas[bar:, :w] = top_down_a
    canvas[bar:, w + gap:] = top_down_b
    canvas[bar:, w:w + gap, :3] = 0.10
    draw_text(canvas, label_a, 14, 9, scale, 1.0)
    draw_text(canvas, label_b, w + gap + 14, 9, scale, 1.0)
    return np.ascontiguousarray(canvas[::-1])


# ===========================================================================
# 描画の子プロセス側
# ===========================================================================

def _import_package():
    """このファイルが入っているパッケージを通常の import で読む(親が PYTHONPATH と --python-use-system-env を付けて起動している。util.child_env)。"""
    name = os.path.basename(_PKG_DIR)
    try:
        return importlib.import_module(name)
    except ImportError:
        print("[stage2pmx preview][ERROR] Cannot load the package '%s' (PYTHONPATH must include '%s')" % (name, os.path.dirname(_PKG_DIR)))
        raise SystemExit(2)


def _log(msg):
    print("[preview] " + msg)
    sys.stdout.flush()


def _try_set(obj, name, value):
    try:
        setattr(obj, name, value)
        return True
    except Exception:  # noqa: BLE001
        return False


def _engine_id(kind):
    import bpy
    if kind == "WORKBENCH":
        return "BLENDER_WORKBENCH"
    items = list(bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys())
    for it in items:
        if it.startswith("BLENDER_EEVEE"):      # 4.2 は NEXT 付き、4.1 以前・5.x は付かない。名前に頼らず探す
            return it
    raise RuntimeError(T("This Blender has no EEVEE"))


def _pmx_points(models, scale):
    """PMX の頂点を Blender のワールド座標に戻した点 (N,3)。(PMX は (x, z, y) * scale)"""
    chunks = []
    for m in models:
        p = np.asarray(m.positions, dtype=np.float64)
        if len(p):
            chunks.append(np.stack([p[:, 0], p[:, 2], p[:, 1]], axis=1) / scale)
    return np.concatenate(chunks) if chunks else np.zeros((1, 3))


def _set_world(scene, color=(0.62, 0.64, 0.68), strength=0.55):
    import bpy
    w = bpy.data.worlds.new("s2p_preview_world")
    if bpy.app.version < (5, 0, 0):
        _try_set(w, "use_nodes", True)       # 5.0 以降は常にノード(use_nodes は将来削除される)
    ok = False
    try:
        nt = w.node_tree
        bg = nt.nodes.get("Background") if nt is not None else None
        if bg is not None:
            bg.inputs["Color"].default_value = (color[0], color[1], color[2], 1.0)
            bg.inputs["Strength"].default_value = strength
            ok = True
    except Exception:  # noqa: BLE001
        ok = False
    if not ok:
        _try_set(w, "color", color)
    scene.world = w


def _setup_scene(scene, cam, engine_id, filepath, big=False):
    """カメラ・光・背景・描画の設定を、変換前と変換後で全く同じにする。
    big=True(頂点が100万を超える巨大なステージ)のときは、影の細かさを半分にする(EEVEE の影の枠が足りなくなり、四角い黒いシミが出るのを防ぐ)。"""
    import bpy
    from mathutils import Vector

    src = cam.get("src")
    if src is not None:
        # シーンのカメラ: レンズ・シフト・クリップなどを丸ごと写した複製を、同じ位置に置く
        cdata = src.data.copy()
        cdata.name = "s2p_preview_cam"
        try:
            cdata.dof.use_dof = False
        except Exception:  # noqa: BLE001
            pass
        cdata.clip_end = max(float(cdata.clip_end), float(cam.get("far_need", 0.0)))
        cobj = bpy.data.objects.new("s2p_preview_cam", cdata)
        scene.collection.objects.link(cobj)
        cobj.matrix_world = src.matrix_world.copy()
    else:
        cdata = bpy.data.cameras.new("s2p_preview_cam")
        cdata.lens = cam["lens"]
        cdata.sensor_width = cam["sensor"]
        _try_set(cdata, "sensor_fit", "HORIZONTAL")
        cdata.clip_start = cam["near"]
        cdata.clip_end = cam["far"]
        cobj = bpy.data.objects.new("s2p_preview_cam", cdata)
        scene.collection.objects.link(cobj)
        cobj.location = Vector(cam["location"])
        cobj.rotation_euler = Vector(cam["forward"]).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cobj

    ldata = bpy.data.lights.new("s2p_preview_sun", "SUN")
    ldata.energy = 3.2
    _try_set(ldata, "angle", math.radians(8.0))
    lobj = bpy.data.objects.new("s2p_preview_sun", ldata)
    scene.collection.objects.link(lobj)
    toward_sun = Vector((-0.30, -0.55, 0.78))                 # 上・手前・やや左から
    lobj.rotation_euler = (-toward_sun).to_track_quat("-Z", "Y").to_euler()

    _set_world(scene)

    r = scene.render
    r.engine = engine_id
    rw, rh = cam.get("res", (WIDTH, HEIGHT))
    r.resolution_x, r.resolution_y, r.resolution_percentage = int(rw), int(rh), 100
    _try_set(r, "pixel_aspect_x", 1.0)
    _try_set(r, "pixel_aspect_y", 1.0)
    r.film_transparent = False
    _try_set(r, "use_border", False)
    _try_set(r, "use_compositing", False)
    _try_set(r, "use_sequencer", False)
    _try_set(r, "use_stamp", False)
    _try_set(r, "use_freestyle", False)
    _try_set(r, "use_file_extension", False)
    r.image_settings.file_format = "PNG"
    _try_set(r.image_settings, "color_mode", "RGB")
    _try_set(r.image_settings, "color_depth", "8")
    r.filepath = filepath
    vs = scene.view_settings
    _try_set(vs, "view_transform", "Standard")
    _try_set(vs, "look", "None")
    _try_set(vs, "exposure", 0.0)
    _try_set(vs, "gamma", 1.0)
    _try_set(vs, "use_curve_mapping", False)
    _try_set(scene.display_settings, "display_device", "sRGB")
    if engine_id == "BLENDER_WORKBENCH":
        sh = scene.display.shading
        _try_set(sh, "light", "STUDIO")
        _try_set(sh, "color_type", "TEXTURE")
        _try_set(sh, "show_shadows", True)
        _try_set(sh, "show_cavity", False)
        _try_set(sh, "background_type", "WORLD")
        _try_set(scene.display, "render_aa", "8")
    else:
        ee = scene.eevee
        for name, val in (("taa_render_samples", 12), ("use_raytracing", False), ("use_gtao", False),
                          ("use_motion_blur", False), ("use_bloom", False)):
            _try_set(ee, name, val)
        if big:
            _try_set(ee, "shadow_resolution_scale", 0.5)


def _hide_render(ob):
    try:
        ob.hide_render = True
    except Exception:  # noqa: BLE001
        pass          # 別ファイルからのリンク(読み取り専用)などは変えられない。そのまま描く


def _prepare_before_scene(context, include_hidden, collect_mod):
    """元のシーンを「変換に入れたもの」だけの見た目にする(一時コピー上なので自由に変えてよい)。"""
    scene = context.scene
    vl = context.view_layer
    touched_emitters = []         # 設定を書き換えたパーティクルの発生元(終わりに、パーティクルを計算し直す)
    if include_hidden:
        collect_mod.unhide_all(context)
    else:
        hrc = collect_mod._collection_hide_render_set(scene)
        try:
            sources = collect_mod._instance_source_names(scene, vl, hrc)
        except Exception:  # noqa: BLE001
            sources = set()
        for ob in scene.objects:
            reason = collect_mod.hide_reason(ob, vl, hrc)
            # ビューレイヤー除外は、そのまま描かれない(複製の元になっていても、複製は描かれる)ので触らない
            if reason in ("hidden", "render_disabled", "camera_invisible", "holdout"):
                if reason == "hidden" and ob.name in sources:
                    continue       # 目のアイコンで隠した『複製の元』(紙吹雪の1枚など)。レンダーを切ると複製まで消えてしまうので、そのままにする(元の形が写っても、複製が写るほうを優先)
                _hide_render(ob)
            elif collect_mod.hides_own_body(ob):
                try:
                    if ob.show_instancer_for_render:          # すでにオフなら触らない(値を書くだけで、パーティクルの計算がやり直しになり、複製が消えることがある)
                        ob.show_instancer_for_render = False  # 複製の発生元の本体は PMX に入れていない(複製した形だけ描く)
                        touched_emitters.append(ob)
                except Exception:  # noqa: BLE001
                    pass
    _prepare_before_scene.touched = touched_emitters
    # ヘアカーブ(CURVES)も残す。PMX には細い柱のメッシュにして入れているので、変換前後で毛の見た目を見比べられる
    # (メッシュにできなくて入らなかった毛は、変換前にだけ写る。入らなかったことに気付けるように、隠さない)
    keep = {"MESH", "CURVE", "SURFACE", "META", "FONT", "EMPTY", "CURVES"}
    for ob in scene.objects:
        if ob.type not in keep:
            _hide_render(ob)               # ライト・カメラ・グリースペンシルなど、PMX に入らないもの
            continue
        slots = [s.material for s in getattr(ob, "material_slots", [])]
        if ob.type == "MESH" and slots and all(collect_mod._orig_mat_volume_only(m) for m in slots):
            _hide_render(ob)               # ボリューム(霧・光線)だけの物は PMX に入れていない
            continue
        # パスで描くヘア(パーティクルの毛)は PMX に入らない
        for mod in getattr(ob, "modifiers", []):
            try:
                if mod.type == "PARTICLE_SYSTEM" and mod.particle_system.settings.type == "HAIR" \
                        and mod.particle_system.settings.render_type == "PATH":
                    mod.show_render = False
            except Exception:  # noqa: BLE001
                pass


def _resimulate_particles(scene, emitters):
    """パーティクルの設定を書き換えると、計算が最初からやり直しになる(現在のフレームだけ開くと、複製が出る前の状態になる)。
    開始フレームから現在のフレームまで1コマずつ進めて、元と同じ位置の複製が出るようにする。"""
    if not emitters:
        return
    try:
        cur = int(scene.frame_current)
        start = cur
        for ob in emitters:
            for ps in getattr(ob, "particle_systems", []):
                if ps.settings is not None:
                    start = min(start, int(ps.settings.frame_start))
        if cur - start > 400:
            start = cur - 400
        for f in range(start, cur + 1):
            scene.frame_set(f)
    except Exception:  # noqa: BLE001
        try:
            scene.frame_set(scene.frame_current)
        except Exception:  # noqa: BLE001
            pass


def _use_only_active_view_layer(context):
    """描くのは、開いている(アクティブな)ビューレイヤーだけにする。
    ビューレイヤーが2つ以上あるシーンでは、何もしないと先頭のレイヤーが描かれ、変換した中身(開いているレイヤー)と違う絵になる。"""
    scene = context.scene
    name = context.view_layer.name
    try:
        for v in scene.view_layers:
            v.use = (v.name == name)
    except Exception:  # noqa: BLE001
        pass
    for attr in ("use_compositing", "use_sequencer"):
        try:
            setattr(scene.render, attr, False)       # コンポジット・シーケンサーが別のレイヤー・別の画像を差し込まないように
        except Exception:  # noqa: BLE001
            pass


def _build_mesh(name, model, scale, n_mats):
    """PmxModel を Blender のメッシュにする(座標を戻す: PMX (x,y,z)*scale -> Blender (x, z, y)/scale)。"""
    import bpy
    pos_p = np.asarray(model.positions, dtype=np.float64)
    nrm_p = np.asarray(model.normals, dtype=np.float64)
    uv_p = np.asarray(model.uvs, dtype=np.float64)
    nv = len(pos_p)
    faces = np.asarray(model.faces, dtype=np.int64)
    nf = len(faces)
    pos = np.stack([pos_p[:, 0], pos_p[:, 2], pos_p[:, 1]], axis=1) / float(scale)
    nrm = np.stack([nrm_p[:, 0], nrm_p[:, 2], nrm_p[:, 1]], axis=1)
    faces = faces[:, ::-1]                       # 書くときに反転しているので戻す
    # 三角形の向きを、頂点の法線に合わせて揃える(負のスケールの配置などで向きがばらついていても、表が正しく描かれる)
    p0, p1, p2 = pos[faces[:, 0]], pos[faces[:, 1]], pos[faces[:, 2]]
    gn = np.cross(p1 - p0, p2 - p0)
    an = nrm[faces[:, 0]] + nrm[faces[:, 1]] + nrm[faces[:, 2]]
    flip = (gn * an).sum(axis=1) < 0
    faces = faces.copy()
    faces[flip] = faces[flip][:, [0, 2, 1]]
    del p0, p1, p2, gn, an

    me = bpy.data.meshes.new(name)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", pos.astype(np.float32).ravel())
    me.loops.add(nf * 3)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(0, nf * 3, 3, dtype=np.int32))
    try:
        me.polygons.foreach_set("loop_total", np.full(nf, 3, dtype=np.int32))
    except Exception:  # noqa: BLE001
        pass                                      # Blender 4.0 以降は不要(読み取り専用)
    counts = np.array([m.face_count for m in model.materials], dtype=np.int64)
    idx = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    if len(idx) != nf:
        idx = np.zeros(nf, dtype=np.int32)
    me.polygons.foreach_set("material_index", np.clip(idx, 0, max(0, n_mats - 1)).astype(np.int32))
    me.update(calc_edges=True)

    uvl = me.uv_layers.new(name="UVMap")
    uvs = uv_p[faces.ravel()].copy()
    uvs[:, 1] = 1.0 - uvs[:, 1]
    try:
        uvl.uv.foreach_set("vector", uvs.astype(np.float32).ravel())
    except Exception:  # noqa: BLE001
        uvl.data.foreach_set("uv", uvs.astype(np.float32).ravel())

    try:
        me.polygons.foreach_set("use_smooth", np.ones(nf, dtype=bool))
        n_list = nrm.astype(np.float32)
        ln = np.linalg.norm(n_list, axis=1, keepdims=True)
        n_list = n_list / np.where(ln < 1e-8, 1.0, ln)
        me.normals_split_custom_set_from_vertices(n_list.tolist() if nv < 400000 else n_list)
    except Exception:  # noqa: BLE001
        try:
            me.polygons.foreach_set("use_smooth", np.zeros(nf, dtype=bool))   # 法線を設定できなければ面ごとの陰影
        except Exception:  # noqa: BLE001
            pass
    return me


def _srgb_to_linear(c):
    c = max(0.0, min(1.0, float(c)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _make_pmx_material(i, pm, img):
    import bpy
    name = "pmx%03d_%s" % (i, str(pm.name)[:40])
    mat = bpy.data.materials.new(name)
    d = tuple(float(c) for c in pm.diffuse)
    alpha = max(0.0, min(1.0, d[3]))
    # MMD は色管理をしない(PMX の色の値がそのまま画面の値になる)ので、Blender には『画面の値』として渡す(= リニアに直して入れる)。
    # こうすると、画像の材質(画像は画面の値のまま)と同じ扱いになり、MMD での見え方に近づく
    lin = tuple(_srgb_to_linear(c) for c in d[:3])
    mat.diffuse_color = (lin[0], lin[1], lin[2], alpha)
    _try_set(mat, "use_backface_culling", not bool(pm.double_sided))
    if bpy.app.version < (5, 0, 0):
        _try_set(mat, "use_nodes", True)
    nt = mat.node_tree
    bsdf = None
    if nt is not None:
        for n in nt.nodes:
            if n.type == "BSDF_PRINCIPLED":
                bsdf = n
                break
    if bsdf is None:
        return mat
    bsdf.inputs["Base Color"].default_value = (lin[0], lin[1], lin[2], 1.0)
    _try_set(bsdf.inputs["Roughness"], "default_value", 0.85)
    for nm in ("Specular IOR Level", "Specular"):
        if nm in bsdf.inputs:
            _try_set(bsdf.inputs[nm], "default_value", 0.15)
            break
    translucent = alpha < 0.999
    tex_alpha = False
    cutout = False
    if img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.location = (-420, 0)
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        tex_alpha = getattr(img, "depth", 24) == 32 and getattr(img, "alpha_mode", "NONE") != "NONE"
        if tex_alpha:
            if translucent:
                mul = nt.nodes.new("ShaderNodeMath")
                mul.operation = "MULTIPLY"
                mul.inputs[1].default_value = alpha
                nt.links.new(tex.outputs["Alpha"], mul.inputs[0])
                nt.links.new(mul.outputs[0], bsdf.inputs["Alpha"])
            else:
                # 葉っぱのような切り抜き(画像のアルファだけ)。半透明の並べ替えで葉が抜けて見えないよう、0.5 で切って「切り抜き」として描く
                cut = nt.nodes.new("ShaderNodeMath")
                cut.operation = "GREATER_THAN"
                cut.inputs[1].default_value = 0.5
                nt.links.new(tex.outputs["Alpha"], cut.inputs[0])
                nt.links.new(cut.outputs[0], bsdf.inputs["Alpha"])
                cutout = True
    if not tex_alpha:
        bsdf.inputs["Alpha"].default_value = alpha
    if translucent or tex_alpha:
        if cutout:
            if hasattr(mat, "surface_render_method"):
                _try_set(mat, "surface_render_method", "DITHERED")
            elif hasattr(mat, "blend_method"):
                _try_set(mat, "blend_method", "HASHED")
        else:
            if hasattr(mat, "surface_render_method"):
                _try_set(mat, "surface_render_method", "BLENDED")
            elif hasattr(mat, "blend_method"):
                _try_set(mat, "blend_method", "BLEND")
            if hasattr(mat, "show_transparent_back"):
                _try_set(mat, "show_transparent_back", False)
    return mat


def _build_after(scene, models, pmx_paths, scale):
    """変換後の PMX から、描くためのシーン(メッシュ + 材質)を組み立てる。"""
    import bpy
    pmx_reader = importlib.import_module(_import_package().__name__ + ".pmx_reader")      # スクリプトとして動くときも使えるよう、相対ではなく通常の import
    img_cache = {}

    def load_img(pmx_path, rel):
        path = pmx_reader.texture_file(pmx_path, rel)
        if path in img_cache:
            return img_cache[path]
        img = None
        if os.path.isfile(path):
            try:
                img = bpy.data.images.load(path, check_existing=True)
                if img.size[0] <= 0 or img.size[1] <= 0:
                    img = None
            except Exception:  # noqa: BLE001
                img = None
        img_cache[path] = img
        return img

    for k, (model, pmx_path) in enumerate(zip(models, pmx_paths)):
        if model.vertex_count() == 0 or model.face_count() == 0:
            continue
        me = _build_mesh("pmx_%d" % k, model, scale, len(model.materials))
        for i, pm in enumerate(model.materials):
            img = load_img(pmx_path, model.textures[pm.texture]) if 0 <= pm.texture < len(model.textures) else None
            me.materials.append(_make_pmx_material(i, pm, img))
        ob = bpy.data.objects.new("pmx_%d" % k, me)
        scene.collection.objects.link(ob)


def _render(scene):
    import bpy
    bpy.ops.render.render(write_still=True, scene=scene.name)
    if not os.path.isfile(scene.render.filepath) or os.path.getsize(scene.render.filepath) == 0:
        raise RuntimeError(T("Rendering finished but no image was produced"))


def _read_rgba(path):
    import bpy
    img = bpy.data.images.load(path, check_existing=False)
    try:
        w, h = img.size
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
    finally:
        bpy.data.images.remove(img)
    return buf.reshape(h, w, 4)


def _write_rgba(path, arr):
    import bpy
    h, w = arr.shape[:2]
    img = bpy.data.images.new("s2p_preview_compare", w, h, alpha=False)
    try:
        img.pixels.foreach_set(np.ascontiguousarray(arr, dtype=np.float32).ravel())
        img.filepath_raw = path
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)


def _worker(args):
    global T
    import bpy
    pkg = _import_package()
    i18n = importlib.import_module(pkg.__name__ + ".i18n")
    i18n.set_language(args.lang)
    T = i18n.T
    collect_mod = importlib.import_module(pkg.__name__ + ".collect")
    pmx_reader = importlib.import_module(pkg.__name__ + ".pmx_reader")

    t0 = time.time()
    scale = float(args.scale)
    models = [pmx_reader.load(p) for p in args.pmx]
    _log(T("Read the PMX (files: %d, %.1f s)") % (len(models), time.time() - t0))
    points = _pmx_points(models, scale)
    cam = None
    view = "overview"
    try:
        cam = _scene_camera_view(bpy.context.scene, points)
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        _log(T("Could not use the scene camera (%s). Using a view of the whole stage") % exc)
        cam = None
    if cam is not None:
        view = "camera:" + cam["name"]
    else:
        cam = frame_camera(points)
    engine_id = _engine_id(args.engine)
    _log(T("Engine: %s / view: %s") % (engine_id, view))

    out = {"before": os.path.join(args.out_dir, "before.png"),
           "after": os.path.join(args.out_dir, "after.png"),
           "compare": os.path.join(args.out_dir, "compare.png")}

    # --- 変換前(元のシーン) ---
    ctx = bpy.context
    scene = ctx.scene
    _prepare_before_scene(ctx, bool(args.include_hidden), collect_mod)
    _use_only_active_view_layer(ctx)
    _resimulate_particles(scene, getattr(_prepare_before_scene, "touched", []))
    big = len(points) > 1_000_000
    _setup_scene(scene, cam, engine_id, out["before"], big=big)
    t1 = time.time()
    _render(scene)
    _log(T("Rendered the before image (%.1f s)") % (time.time() - t1))

    # --- 変換後(PMX) ---
    scene2 = bpy.data.scenes.new("s2p_preview_after")
    _build_after(scene2, models, args.pmx, scale)
    _setup_scene(scene2, cam, engine_id, out["after"], big=big)
    t2 = time.time()
    _render(scene2)
    _log(T("Rendered the after image (%.1f s)") % (time.time() - t2))

    # --- 比較(左右に並べる) ---
    a, b = _read_rgba(out["before"]), _read_rgba(out["after"])
    if a.shape != b.shape:
        raise RuntimeError(T("The before and after images have different sizes"))
    _write_rgba(out["compare"], compose_compare(a, b))
    return {"ok": True, "engine": "EEVEE" if engine_id.startswith("BLENDER_EEVEE") else "WORKBENCH",
            "view": view, "files": out, "seconds": round(time.time() - t0, 1)}


def _worker_main():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    p = argparse.ArgumentParser(prog="stage2pmx preview")
    p.add_argument("--pmx", action="append", default=[])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--engine", default="EEVEE", choices=["EEVEE", "WORKBENCH"])
    p.add_argument("--scale", default="12.5")
    p.add_argument("--include-hidden", action="store_true")
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--result", default=None)
    p.add_argument("--lang", choices=["auto", "en", "ja"], default="en")
    args = p.parse_args(argv)
    result_path = args.result or os.path.join(args.out_dir, "result.json")

    # 時間切れは親(_run_worker)が proc.wait(timeout) で見張って止める(子はスレッドを使わない)
    try:
        res = _worker(args)
        code = 0
    except BaseException as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        res = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
        code = 1
    try:
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False)
    except OSError:
        code = 1
    sys.stdout.flush()
    return code


if __name__ == "__main__":
    sys.exit(_worker_main())
