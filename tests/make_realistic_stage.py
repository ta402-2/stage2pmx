# -*- coding: utf-8 -*-
"""
make_realistic_stage.py  --  「それっぽいライブ会場のステージ」を1つ作る(v0.2 の総合テスト用)

実行(必ず --factory-startup。利用者のBlender設定を汚さない):
    "/Applications/Blender.app/Contents/MacOS/Blender" -b --factory-startup \
        -P tests/make_realistic_stage.py -- <出力先ディレクトリ>

出力:
    <出力先>/realistic_stage.blend
    <出力先>/realistic_stage.manifest.json   ← 「意図」の一覧(どの材質は画像/ベイク/単色か、隠したもの等)
    <出力先>/textures/*.png,jpg,webp,hdr ...   画像(.blend は相対パス参照)
    <出力先>/assets/a/b/logo_gold.png          ← 画像探索テスト用(.blendは別の場所を指している)
    <出力先の1つ上>/parent_banner.png          ← 同上(親フォルダ探索)

含めるもの(MMD Tools そのままだと手作業が要る点を、実物の規模でぜんぶ踏む):
    床(画像+Mappingタイル)、LEDスクリーン(発光+画像)、トラス(カーブ+配列)、スピーカー(コレクション
    インスタンス)、照明リグ(ジオメトリノードのインスタンス)、階段、ガラス(半透明)、旗・バナー(アルファ付き画像)、
    計算で作った金属(プロシージャル)、頂点カラーの装飾、空オブジェクトの下の小物群、テキスト、メタボール、
    パーティクル、複数UV、隠した下書き(目/モニター/レンダー無効/コレクション/ビューレイヤー除外)、
    パック画像・生成画像・WebP/HDR画像・見つからない画像・別の場所にある画像、日本語名/長い名前/PMXに
    書けない文字を含む名前、負のスケール、共有メッシュ(リンク複製)、複数材質の1オブジェクト、材質無しの
    オブジェクト、モディファイア(配列/ミラー/ソリッド化/サブディビ/ウェーブ)。

対象規模: 100〜300 オブジェクト、10〜20万頂点程度(PMX頂点は法線/UVの境界で増える)。
トップレベルの親オブジェクトは100個未満(= 既定の「パーツ = 一番上の親」になる規模)に収める。
"""

import json
import math
import os
import random
import sys

import bpy
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_scenelib as L  # noqa: E402

# ---------------------------------------------------------------------------
# 引数
# ---------------------------------------------------------------------------


def _out_dir():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    if not rest:
        raise SystemExit("出力先ディレクトリを指定してください: -- <出力先ディレクトリ>")
    return os.path.abspath(rest[0])


OUT = _out_dir()
TEX = os.path.join(OUT, "textures")
ASSETS = os.path.join(OUT, "assets", "a", "b")
PARENT_DIR = os.path.dirname(OUT)
BLEND = os.path.join(OUT, "realistic_stage.blend")
MANIFEST = os.path.join(OUT, "realistic_stage.manifest.json")
os.makedirs(TEX, exist_ok=True)
os.makedirs(ASSETS, exist_ok=True)

RNG = random.Random(20261001)

IMGSTAT = {}   # 画像ファイル名(basename) -> {"size": [w,h], "mean": [r,g,b], "std": x}  (元の画素から計算した「正解」)


def mk(name, arr, path, fmt="PNG"):
    """画像を書き出して読み直し、期待値(大きさ・平均色・ばらつき)を記録する"""
    img = L.make_image_file(name, arr, path, fmt)
    rgb = arr[..., :3].reshape(-1, 3)
    IMGSTAT[os.path.basename(path)] = {"size": [int(arr.shape[1]), int(arr.shape[0])], "mean": [float(x) for x in rgb.mean(axis=0)],
                                       "std": float(rgb.std(axis=0).mean()), "format": fmt}
    return img

# 「意図」の記録(テストの判定に使う)。材質ごとの期待と、隠したもの等。
M = {
    "scene": "realistic",
    "materials": {},        # 材質名 -> 意図
    "hidden": {},           # オブジェクト名 -> 許容する除外理由のリスト
    "not_geometry": [],     # ライト・カメラ
    "must_not_materials": [],  # PMXに出てはいけない材質(下書きにしか使っていない)
    "expect_manual": [],    # 「手作業が必要」に名前が出るべき材質/画像
    "names": {},            # 名前関係(長い名前・日本語・不正文字)の意図
    "notes": [],
}


def intent(mat, **kw):
    """材質の意図を記録して、そのまま返す。
    kind: SIMPLE_IMAGE|FLAT|COMPLEX
    texture: 画像ファイル名(basename) / must_texture: 画像またはベイクの何かが付くこと
    baked: True/False / flat_color: 単色の期待値 / alpha_mode: OPAQUE|VALUE|IMAGE_ALPHA / alpha_value
    grey_ok: 灰色(0.8)の代用でも良い(= 意図した代用) / soft: 判断が設計次第で割れるもの(不一致は警告止まり)
    """
    kw.setdefault("grey_ok", False)
    kw.setdefault("double_sided", not getattr(mat, "use_backface_culling", False))
    src = kw.pop("image_src", None) or kw.get("texture")
    st = IMGSTAT.get(src) if src else None
    if st is not None:
        kw.setdefault("image_size", st["size"])
        if st["mean"] is not None and st["format"] in ("PNG", "JPEG", "WEBP"):
            kw.setdefault("image_mean", st["mean"])
            kw.setdefault("image_mean_tol", 0.03 if st["format"] == "PNG" else 0.07)
    elif kw.get("kind") == "COMPLEX":
        kw.setdefault("image_nonflat", True)
    M["materials"][mat.name] = kw
    return mat


def hid(name, reasons, level="must"):
    """隠した(PMXに出てはいけない)オブジェクトの記録。level=must: 下書き(出たら失敗) / should: 複製元(列挙されるのが望ましい)"""
    M["hidden"][name] = {"reasons": list(reasons), "level": level}


def col(name, parent=None):
    return L.new_collection(name, parent)



def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


# ---------------------------------------------------------------------------
# 画像
# ---------------------------------------------------------------------------

def make_textures():
    T = {}
    T["floor_tile"] = mk("floor_tile", L.tex_checker(256, 256, 4, (0.10, 0.10, 0.12), (0.22, 0.22, 0.26), line=(0.85, 0.7, 0.25)), os.path.join(TEX, "floor_tile.png"))
    T["riser_wood"] = mk("riser_wood", L.tex_gradient(128, 128, (0.55, 0.33, 0.15), (0.30, 0.17, 0.07), stripes=8), os.path.join(TEX, "riser_wood.png"))
    T["screen_content"] = mk("screen_content", L.tex_gradient(256, 144, (0.1, 0.9, 0.9), (0.9, 0.1, 0.6), stripes=16), os.path.join(TEX, "screen_content.jpg"), "JPEG")
    T["grille"] = mk("grille", L.tex_checker(64, 64, 16, (0.05, 0.05, 0.05), (0.12, 0.12, 0.12)), os.path.join(TEX, "grille.png"))
    T["stairs_diamond"] = mk("stairs_diamond", L.tex_checker(128, 128, 8, (0.35, 0.35, 0.38), (0.5, 0.5, 0.55), line=(0.2, 0.2, 0.22)), os.path.join(TEX, "stairs_diamond.png"))
    T["banner_a"] = mk("banner_a", L.tex_banner_rgba(128, 192, (0.85, 0.1, 0.15)), os.path.join(TEX, "banner_a.png"))
    T["flag_b"] = mk("flag_b", L.tex_gradient(128, 64, (0.1, 0.2, 0.8), (0.9, 0.9, 1.0), stripes=4), os.path.join(TEX, "flag_b.png"))
    T["crate_wood"] = mk("crate_wood", L.tex_checker(64, 64, 4, (0.6, 0.45, 0.2), (0.5, 0.36, 0.15), line=(0.3, 0.2, 0.08)), os.path.join(TEX, "crate_wood.png"))
    T["pillar_body"] = mk("pillar_body", L.tex_gradient(64, 128, (0.8, 0.8, 0.85), (0.4, 0.4, 0.5), stripes=6), os.path.join(TEX, "pillar_body.png"))
    T["uv2_marker"] = mk("uv2_marker", L.tex_checker(64, 64, 2, (0.9, 0.1, 0.1), (0.1, 0.1, 0.9)), os.path.join(TEX, "uv2_marker.png"))
    T["poster_a"] = mk("poster_a", L.tex_checker(128, 128, 8, (0.9, 0.2, 0.2), (0.95, 0.95, 0.95)), os.path.join(TEX, "poster_a.png"))
    T["poster_b"] = mk("poster_b", L.tex_gradient(128, 128, (0.1, 0.1, 0.9), (0.9, 0.9, 0.1)), os.path.join(TEX, "poster_b.png"))
    # WebP / HDR(MMDでは読めない形式 -> PNG化が必要)
    try:
        T["sign_webp"] = mk("sign_webp", L.tex_checker(128, 64, 4, (0.9, 0.5, 0.1), (0.2, 0.1, 0.05)), os.path.join(TEX, "sign_webp.webp"), "WEBP")
    except Exception as exc:  # noqa: BLE001
        M["notes"].append(f"WebP を書き出せなかったので PNG で代用: {exc}")
        T["sign_webp"] = mk("sign_webp", L.tex_checker(128, 64, 4, (0.9, 0.5, 0.1), (0.2, 0.1, 0.05)), os.path.join(TEX, "sign_webp.png"))
    T["sign_hdr"] = mk("sign_hdr", L.tex_gradient(128, 64, (2.0, 0.2, 0.2), (0.2, 0.2, 2.0), stripes=4), os.path.join(TEX, "sign_hdr.hdr"), "HDR")
    # 日本語+空白のファイル名
    T["sign_jp"] = mk("ロゴ 看板", L.tex_checker(64, 64, 4, (0.95, 0.85, 0.2), (0.1, 0.1, 0.1)), os.path.join(TEX, "ロゴ 看板.png"))
    # .blend が別の場所(//missing_here/)を指しているが、実体は assets/a/b/ にある(下3階層探索のテスト)
    real_deep = mk("logo_gold_real", L.tex_checker(64, 64, 4, (1.0, 0.8, 0.2), (0.6, 0.4, 0.05)), os.path.join(ASSETS, "logo_gold.png"))
    bpy.data.images.remove(real_deep)
    img = bpy.data.images.new("logo_gold.png", 4, 4, alpha=True)
    img.source = "FILE"
    img.filepath = "//missing_here/logo_gold.png"
    T["logo_gold"] = img
    # 親フォルダにだけある画像(親フォルダ探索のテスト)
    real_parent = mk("parent_banner_real", L.tex_gradient(64, 64, (0.2, 0.9, 0.3), (0.05, 0.3, 0.1), stripes=4), os.path.join(PARENT_DIR, "parent_banner.png"))
    bpy.data.images.remove(real_parent)
    img = bpy.data.images.new("parent_banner.png", 4, 4, alpha=True)
    img.source = "FILE"
    img.filepath = "//textures/parent_banner.png"
    T["parent_banner"] = img
    # どこにも無い画像(手作業が必要になる)
    img = bpy.data.images.new("ghost_texture.png", 4, 4, alpha=True)
    img.source = "FILE"
    img.filepath = "//textures/ghost_texture.png"
    T["ghost"] = img
    # パック画像(ファイルは消して .blend の中だけに持つ)
    p = os.path.join(TEX, "poster_packed.png")
    pk = mk("poster_packed", L.tex_checker(64, 64, 4, (0.2, 0.9, 0.9), (0.9, 0.2, 0.9)), p)
    pk.pack()
    try:
        os.remove(p)       # 実ファイルは消す(.blend の中だけに画像がある状態)
    except OSError:
        pass
    T["poster_packed"] = pk
    # 生成画像(ファイルも無く、パックもしていない。UVグリッド)
    gen = bpy.data.images.new("uv_grid_generated", 128, 128, alpha=False)
    gen.generated_type = "COLOR_GRID"
    T["uv_grid_generated"] = gen
    IMGSTAT["uv_grid_generated.png"] = {"size": [128, 128], "mean": None, "std": None, "format": "GENERATED"}
    return T


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------

def main():
    reset()
    T = make_textures()

    # コレクション
    c_main = col("Stage_Main")
    c_screens = col("Screens")
    c_truss = col("Truss")
    c_spk = col("Speakers")
    c_spk_src = col("Speaker_src")
    c_light = col("Lighting")
    c_rig_parts = col("Rig_Parts")
    c_stairs = col("Stairs")
    c_glass = col("Glass")
    c_banners = col("Banners")
    c_signs = col("Signs")
    c_band = col("Band")
    c_props = col("Props")
    c_decor = col("Decor")
    c_conf = col("Confetti")
    c_misc = col("Misc")
    c_drafts = col("Drafts")
    c_old = col("Old_Version")

    # ---------------- 床まわり(画像 + Mapping タイル) ----------------
    m_floor = intent(L.mat_image("Floor_Tile", T["floor_tile"], roughness=0.35, mapping=((0, 0, 0), (0, 0, 0), (6, 4, 1)), extension="REPEAT"),
                     kind="SIMPLE_IMAGE", texture="floor_tile.png", baked=False, alpha_mode="OPAQUE",
                     uv_u_range=[0.0, 6.0], uv_v_range=[-3.0, 1.0], tile_alt_baked_uv=[0.0, 1.0])
    me = L.mesh_grid("Stage_Floor", 24, 14, 96, 56)
    me.materials.append(m_floor)
    L.add_obj("Stage_Floor", me, c_main, loc=(0, 0, 0.0))

    m_black = intent(L.mat_flat("Apron_Black", (0.02, 0.02, 0.025), roughness=0.2), kind="FLAT", baked=False, flat_color=(0.02, 0.02, 0.025), alpha_mode="OPAQUE")
    L.add_obj("Stage_Apron", L.mesh_from_bm("Stage_Apron", L.bm_cube((24, 1.0, 0.3), (0, -7.5, 0.15))), c_main, materials=[m_black])

    m_wood = intent(L.mat_image("Riser_Wood", T["riser_wood"], roughness=0.8), kind="SIMPLE_IMAGE", texture="riser_wood.png", baked=False, alpha_mode="OPAQUE")
    for i, (x, sx) in enumerate(((-8.0, 5.0), (8.0, 5.0))):
        L.add_obj(f"Riser_{'L' if x < 0 else 'R'}", L.mesh_from_bm(f"Riser_{i}", L.bm_cube((sx, 3.5, 0.8), (0, 0, 0.4))), c_main,
                  loc=(x, 3.0, 0.0), materials=[m_wood])

    m_wall = intent(L.mat_procedural("Back_Wall_Noise", "noise_metal", metallic=0.2), kind="COMPLEX", baked=True, must_texture=True, alpha_mode="OPAQUE")
    wall = L.add_obj("Back_Wall", L.mesh_grid("Back_Wall", 26, 9, 4, 4), c_main, loc=(0, 7.2, 4.5), rot=(math.radians(90), 0, 0), materials=[m_wall])

    m_vel = intent(L.mat_flat("Curtain_Velvet", (0.45, 0.03, 0.05), roughness=0.9, culling=False), kind="FLAT", baked=False, flat_color=(0.45, 0.03, 0.05), alpha_mode="OPAQUE", double_sided=True)
    for side, x in (("L", -12.4), ("R", 12.4)):
        cm = L.mesh_grid(f"Curtain_{side}", 3.0, 8.0, 40, 60)
        o = L.add_obj(f"Curtain_{side}", cm, c_main, loc=(x, 6.5, 4.2), rot=(math.radians(90), 0, 0), materials=[m_vel])
        wv = o.modifiers.new("Wave", "WAVE")
        wv.height = 0.18
        wv.width = 0.5
        wv.narrowness = 3.0
        wv.use_normal = True
        wv.time_offset = 0.0
        wv.speed = 0.0

    # 客席エリア: 高密度グリッド(単色)。メッシュデータで凸凹を付けて頂点数の厚みにする
    m_crowd = intent(L.mat_flat("Crowd_Floor", (0.08, 0.08, 0.10), roughness=0.9), kind="FLAT", baked=False, flat_color=(0.08, 0.08, 0.10), alpha_mode="OPAQUE")
    crowd = L.mesh_grid("Crowd_Area", 40, 24, 200, 120, z_fn=lambda x, y: 0.05 * np.sin(x * 2.3) * np.cos(y * 1.7))
    L.shade_smooth(crowd)
    L.add_obj("Crowd_Area", crowd, c_main, loc=(0, -20.0, -0.4), materials=[m_crowd])

    # ---------------- LED スクリーン(発光) ----------------
    m_led = intent(L.mat_emission_image("LED_Screen_Main", T["screen_content"]), kind=None, must_texture=True, alpha_mode="OPAQUE", soft_kind=True,
                   note="Emissionシェーダー+JPEG。画像かベイクのどちらでも良い(画像のまま使う場合JPEGはMMDで読める)")
    L.add_obj("メインスクリーン左", L.mesh_grid("LEDMainL", 8.0, 4.5, 32, 18), c_screens, loc=(-4.6, 6.9, 5.2), rot=(math.radians(90), 0, 0), materials=[m_led])
    L.add_obj("LED_Main_Center", L.mesh_grid("LEDMainC", 8.0, 4.5, 32, 18), c_screens, loc=(4.6, 6.9, 5.2), rot=(math.radians(90), 0, 0), materials=[m_led])
    m_led_side = intent(L.mat_emission_image("LED_Screen_Side", T["poster_a"], strength=3.0), kind=None, must_texture=True, alpha_mode="OPAQUE", soft_kind=True)
    for side, x, ry in (("L", -10.5, 70), ("R", 10.5, -70)):
        L.add_obj(f"LED_Side_{side}", L.mesh_grid(f"LEDSide{side}", 2.5, 5.0, 10, 20), c_screens, loc=(x, 5.0, 3.5),
                  rot=(math.radians(90), 0, math.radians(ry)), materials=[m_led_side])
    strips_parent = L.add_empty("LED_Strips", c_screens)
    for i, (nm, rgb) in enumerate((("LED_Neon_Pink", (1.0, 0.1, 0.55)), ("LED_Neon_Cyan", (0.05, 0.9, 1.0)), ("LED_Neon_Yellow", (1.0, 0.9, 0.1)))):
        mm = intent(L.mat_emission_flat(nm, rgb, 6.0), kind="FLAT", baked=False, flat_color=rgb, alpha_mode="OPAQUE", soft_kind=True)
        for j in range(2):
            L.add_obj(f"{nm}_Strip{j + 1}", L.mesh_from_bm(f"{nm}_S{j}", L.bm_cube((6.0, 0.08, 0.08))), c_screens,
                      loc=(-6.0 + 12.0 * j, 6.6, 1.0 + 0.5 * i), materials=[mm], parent=strips_parent)
    m_ledvc = intent(L.mat_vertex_color("LED_VColor_Tiles", "Col", emission=True), kind="COMPLEX", baked=True, must_texture=True, alpha_mode="OPAQUE")
    tiles = L.mesh_grid("LED_Floor_Tiles", 8.0, 4.0, 16, 8)
    L.add_vertex_color(tiles, "Col", lambda co: np.concatenate([np.clip(np.stack([np.sin(co[:, 0] * 1.5) * .5 + .5, np.cos(co[:, 1] * 2.0) * .5 + .5, 0.6 + 0 * co[:, 0]], axis=1), 0, 1), np.ones((len(co), 1))], axis=1))
    L.add_obj("LED_Floor_Tiles", tiles, c_screens, loc=(0, -2.0, 0.02), materials=[m_ledvc])

    # ---------------- トラス(カーブ + 配列) ----------------
    m_truss = intent(L.mat_procedural("Truss_Metal", "noise_metal", metallic=1.0, roughness=0.3), kind="COMPLEX", baked=True, must_texture=True, alpha_mode="OPAQUE")
    m_paint = intent(L.mat_flat("Truss_Paint", (0.01, 0.01, 0.012), roughness=0.5, metallic=0.5), kind="FLAT", baked=False, flat_color=(0.01, 0.01, 0.012), alpha_mode="OPAQUE")
    L.add_curve("Truss_Top_Curve", [(-11, 0, 9), (11, 0, 9), (11, 4, 9), (-11, 4, 9)], c_truss, bevel=0.12, closed=True, materials=[m_truss], loc=(0, 0, 0))
    L.add_curve("Truss_Front_Curve", [(-11, -4, 8), (-4, -4, 8.4), (4, -4, 8.4), (11, -4, 8)], c_truss, bevel=0.07, materials=[m_paint], kind="BEZIER")
    for k, nm in enumerate(("Truss_Segment_Long_A", "Truss_Segment_Long_B", "Truss_Segment_Long_C")):
        o = L.add_obj(nm, L.mesh_from_bm(nm, L.bm_cylinder(0.08, 2.0, 16, rings=1)), c_truss, loc=(-9.0 + 0.0, -2 + k * 2.0, 8.0), rot=(0, math.radians(90), 0), materials=[m_truss])
        L.add_array(o, count=9, offset=(0, 0, 2.2))
    pil = L.add_obj("Truss_Col_L", L.mesh_from_bm("TrussCol", L.bm_cylinder(0.15, 1.0, 12, rings=1)), c_truss, loc=(-11.0, 3.5, 0.5), materials=[m_truss])
    L.add_array(pil, count=9, offset=(0, 0, 1.0))
    pil_r = L.add_obj("Truss_Col_R", pil.data, c_truss, loc=(11.0, 3.5, 0.5), scale=(-1.0, 1.0, 1.0))   # 負のスケール + 共有メッシュ
    L.add_array(pil_r, count=9, offset=(0, 0, 1.0))
    bar = L.add_obj("Truss_Bar_Mirror", L.mesh_from_bm("TrussBar", L.bm_cube((1.2, 0.1, 0.1), (0.7, 0, 0))), c_truss, loc=(0, 4.0, 8.4), materials=[m_paint])
    mir = bar.modifiers.new("Mirror", "MIRROR")
    mir.use_axis[0] = True
    L.add_array(bar, count=8, offset=(1.2, 0.0, 0.0))

    # ---------------- スピーカー(コレクションインスタンス) ----------------
    m_spk_black = intent(L.mat_flat("Speaker_Black", (0.03, 0.03, 0.035), roughness=0.4), kind="FLAT", baked=False, flat_color=(0.03, 0.03, 0.035), alpha_mode="OPAQUE")
    m_spk_cone = intent(L.mat_flat("Speaker_Cone", (0.15, 0.15, 0.16), roughness=0.7), kind="FLAT", baked=False, flat_color=(0.15, 0.15, 0.16), alpha_mode="OPAQUE")
    m_grille = intent(L.mat_image("Speaker_Grille", T["grille"], roughness=0.7), kind="SIMPLE_IMAGE", texture="grille.png", baked=False, alpha_mode="OPAQUE")
    L.add_obj("SpkCabinet", L.mesh_from_bm("SpkCabinet", L.bm_cube((1.0, 0.9, 1.6), (0, 0, 0.8))), c_spk_src, materials=[m_spk_black])
    L.add_obj("SpkGrille", L.mesh_grid("SpkGrille", 0.9, 1.4, 6, 8), c_spk_src, loc=(0, -0.451, 0.8), rot=(math.radians(90), 0, 0), materials=[m_grille])
    cone_bm = L.bm_cylinder(0.32, 0.12, 48, rings=6, cap=True, radius2=0.12)
    L.add_obj("SpkWoofer", L.mesh_from_bm("SpkWoofer", cone_bm), c_spk_src, loc=(0, -0.5, 0.55), rot=(math.radians(90), 0, 0), materials=[m_spk_cone])
    for i, (nm, x, rz) in enumerate((("Speaker_L1", -10.5, -20), ("Speaker_L2", -9.0, -20), ("Speaker_L3", -10.5, -20), ("Speaker_L4", -9.0, -20),
                                      ("Speaker_R1", 10.5, 20), ("Speaker_R2", 9.0, 20), ("Speaker_R3", 10.5, 20), ("Speaker_R4", 9.0, 20))):
        e = L.add_empty(nm, c_spk, loc=(x, -4.0, 0.0 if i % 4 < 2 else 1.7), rot=(0, 0, math.radians(rz)), scale=(1.1, 1.1, 1.1))
        e.instance_type = "COLLECTION"
        e.instance_collection = c_spk_src
    m_wedge = intent(L.mat_flat("Monitor_Wedge", (0.04, 0.04, 0.05), roughness=0.6), kind="FLAT", baked=False, flat_color=(0.04, 0.04, 0.05), alpha_mode="OPAQUE")
    wbm = L.bm_cube((0.8, 0.5, 0.35), (0, 0, 0.175))
    wedge_mesh = L.mesh_from_bm("WedgeMesh", wbm)
    wedge_mesh.materials.append(m_wedge)
    wedge_parent = L.add_empty("Wedge_Row", c_spk)
    for i in range(6):   # リンク複製(メッシュを共有)
        L.add_obj(f"Wedge_{i + 1}", wedge_mesh, c_spk, loc=(-5.0 + 2.0 * i, -5.5, 0.3), rot=(0, 0, math.radians(180 + 5 * i)), parent=wedge_parent)

    # ---------------- 照明リグ(GN インスタンス) ----------------
    m_house = intent(L.mat_flat("Lamp_Housing", (0.05, 0.05, 0.06), roughness=0.4, metallic=0.8), kind="FLAT", baked=False, flat_color=(0.05, 0.05, 0.06), alpha_mode="OPAQUE")
    m_lens = intent(L.mat_emission_flat("Lamp_Lens", (1.0, 0.95, 0.8), 10.0), kind="FLAT", baked=False, flat_color=(1.0, 0.95, 0.8), alpha_mode="OPAQUE", soft_kind=True)
    # 照明の筐体: 円筒 + レンズ円盤 を1つのメッシュにして(2材質)、非表示コレクションに置く
    hbm = L.bm_cylinder(0.18, 0.4, 48, rings=4, cap=True, radius2=0.14)
    house_me = L.mesh_from_bm("ParHousing", hbm)
    house_me.materials.append(m_house)
    house_me.materials.append(m_lens)
    for poly in house_me.polygons[-48:]:       # 末尾の面はキャップ。レンズ材質にしておく
        poly.material_index = 1
    proto = L.add_obj("Par_Proto", house_me, c_rig_parts, rot=(math.radians(-90), 0, 0))
    for i, (nm, y, z, cnt, tilt) in enumerate((("LightRig_Front", -3.0, 8.2, 16, 0.6), ("LightRig_Back", 3.5, 8.6, 16, -0.5), ("照明リグ_サイド", 0.5, 7.4, 12, 0.0))):
        ng = L.build_gn_instancer(f"GN_{nm}", proto, count=cnt, line_offset=(1.3, 0.0, 0.0), tilt=tilt, scale=1.0)
        base = L.add_obj(nm, L.mesh_from_bm(f"{nm}_bar", L.bm_cube((0.2, 0.2, 0.2))), c_light, loc=(-10.0 + 0.5 * i, y, z), materials=[m_paint])
        L.add_gn_modifier(base, ng)
    for i in range(4):      # 本物のライト(PMXには入らない)
        sd = bpy.data.lights.new(f"Spot_{i + 1}", "SPOT")
        so = bpy.data.objects.new(f"Spot_{i + 1}", sd)
        c_light.objects.link(so)
        so.location = (-6 + 4 * i, -2, 8)
        M["not_geometry"].append(so.name)
    ar = bpy.data.objects.new("Area_Key", bpy.data.lights.new("Area_Key", "AREA"))
    c_light.objects.link(ar)
    ar.location = (0, -10, 6)
    M["not_geometry"].append("Area_Key")

    # ---------------- 階段 ----------------
    m_tread = intent(L.mat_image("Stairs_Tread", T["stairs_diamond"], roughness=0.5), kind="SIMPLE_IMAGE", texture="stairs_diamond.png", baked=False, alpha_mode="OPAQUE")
    m_chrome = intent(L.mat_flat("Rail_Chrome", (0.8, 0.8, 0.85), roughness=0.1, metallic=1.0), kind="FLAT", baked=False, flat_color=(0.8, 0.8, 0.85), alpha_mode="OPAQUE")
    st = L.add_obj("Stairs_Main", L.mesh_from_bm("Stairs_Main", L.bm_steps(12, 3.0, 0.32, 0.17)), c_stairs, loc=(0, 3.0, 0.8), materials=[m_tread])
    for side, x in (("L", -1.6), ("R", 1.6)):
        L.add_curve(f"Stairs_Rail_{side}", [(0, 0, 1.0), (0, 1.5, 1.9), (0, 3.4, 2.9), (0, 4.2, 3.0)], c_stairs, bevel=0.03, materials=[m_chrome], loc=(x, 3.0, 0.8), kind="BEZIER")

    # ---------------- ガラスパネル(半透明) ----------------
    m_glass = intent(L.mat_flat("Glass_Blue", (0.6, 0.8, 1.0), roughness=0.05, alpha=0.25), kind="FLAT", baked=False, alpha_mode="VALUE", alpha_value=0.25)
    m_smoke = intent(L.mat_flat("Glass_Smoke", (0.1, 0.1, 0.12), roughness=0.1, alpha=0.6), kind="FLAT", baked=False, alpha_mode="VALUE", alpha_value=0.6)
    m_trans = intent(L.mat_flat("Glass_Transmit", (0.9, 0.95, 1.0), roughness=0.0, transmission=1.0), kind="FLAT", baked=False, soft_alpha=True,
                     note="Transmission のみ。MMDへどう写すかは設計次第なので alpha の期待は緩い")
    glass_parent = L.add_empty("Glass_Row", c_glass)
    for i in range(6):
        L.add_obj(f"Glass_Panel_{i + 1}", L.mesh_from_bm(f"GlassP{i}", L.bm_cube((2.0, 0.05, 2.5), (0, 0, 1.25))), c_glass, loc=(-7.5 + 3.0 * i, -6.0, 0.3),
                  materials=[m_glass if i % 3 == 0 else m_smoke if i % 3 == 1 else m_trans], parent=glass_parent)
    # 内側のパネル(透過の前後関係が崩れやすい: 手前と奥に半透明を重ねる)
    L.add_obj("Glass_Back_Panel", L.mesh_from_bm("GlassBack", L.bm_cube((6.0, 0.05, 2.5), (0, 0, 1.25))), c_glass, loc=(0, -6.4, 0.3), materials=[m_glass])
    m_haze = bpy.data.materials.new("Haze_Mixed")
    if hasattr(m_haze, "use_nodes"): m_haze.use_nodes = True   # 6.0 で属性ごと削除予定
    nt = m_haze.node_tree
    nt.nodes.clear()
    o_ = nt.nodes.new("ShaderNodeOutputMaterial")
    mx = nt.nodes.new("ShaderNodeMixShader")
    mx.inputs["Fac"].default_value = 0.5
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    df = nt.nodes.new("ShaderNodeBsdfDiffuse")
    df.inputs["Color"].default_value = (0.9, 0.9, 0.95, 1.0)
    nt.links.new(tr.outputs[0], mx.inputs[1])
    nt.links.new(df.outputs[0], mx.inputs[2])
    nt.links.new(mx.outputs[0], o_.inputs["Surface"])
    L.set_blend(m_haze, "BLEND")
    intent(m_haze, kind=None, alpha_mode="VALUE", soft_alpha=True, soft_kind=True, note="Transparent BSDF を Mix した霞。半透明(VALUE)になるのが理想だが設計次第")
    L.add_obj("Haze_Volume_Plane", L.mesh_grid("Haze", 10.0, 6.0, 2, 2), c_glass, loc=(0, 2.0, 3.0), rot=(math.radians(90), 0, 0), materials=[m_haze])

    # ---------------- 旗・バナー(アルファ付き画像) ----------------
    m_banner = intent(L.mat_image("Banner_Cut", T["banner_a"], roughness=0.7, alpha_from_image=True, blend_mode="CLIP", culling=False),
                      kind="SIMPLE_IMAGE", texture="banner_a.png", baked=False, alpha_mode="IMAGE_ALPHA", double_sided=True)
    banners_parent = L.add_empty("Banners_Row", c_banners)
    for i in range(6):
        L.add_obj(f"Banner_{i + 1}", L.mesh_grid(f"Banner{i}", 1.4, 2.2, 4, 6), c_banners, loc=(-9.0 + 3.6 * i, 7.0, 6.0), rot=(math.radians(90), 0, 0), materials=[m_banner], parent=banners_parent)
    m_flag = intent(L.mat_image("Flag_Cloth", T["flag_b"], roughness=0.9, culling=False), kind="SIMPLE_IMAGE", texture="flag_b.png", baked=False, alpha_mode="OPAQUE", double_sided=True)
    flags_parent = L.add_empty("Flags_Row", c_banners)
    for i in range(4):
        fo = L.add_obj(f"Flag_{i + 1}", L.mesh_grid(f"Flag{i}", 2.4, 1.4, 24, 14), c_banners, loc=(-6.0 + 4.0 * i, -3.0, 9.8), rot=(math.radians(90), 0, math.radians(15 * i)), materials=[m_flag], parent=flags_parent)
        wv = fo.modifiers.new("Wave", "WAVE")
        wv.height = 0.12
        wv.speed = 0.0
        wv.time_offset = 0.0
    m_logo_alpha = intent(L.mat_image("Poster_Mix_Base", T["poster_a"], roughness=0.5), kind="SIMPLE_IMAGE", texture="poster_a.png", baked=False, alpha_mode="OPAQUE")
    L.add_obj("Poster_A", L.mesh_grid("PosterA", 1.5, 2.0, 1, 1), c_banners, loc=(-12.0, 0.0, 2.0), rot=(math.radians(90), 0, math.radians(90)), materials=[m_logo_alpha])
    m_mix = intent(L.mat_mix_images("Poster_Mix", T["poster_a"], T["poster_b"]), kind="COMPLEX", baked=True, must_texture=True, alpha_mode="OPAQUE")
    L.add_obj("Poster_B_Mixed", L.mesh_grid("PosterB", 1.5, 2.0, 1, 1), c_banners, loc=(12.0, 0.0, 2.0), rot=(math.radians(90), 0, math.radians(-90)), materials=[m_mix])
    m_grp = intent(L.mat_node_group("Poster_Group"), kind="COMPLEX", baked=True, must_texture=True, alpha_mode="OPAQUE")
    L.add_obj("Poster_C_NodeGroup", L.mesh_grid("PosterC", 1.5, 2.0, 1, 1), c_banners, loc=(12.0, -3.0, 2.0), rot=(math.radians(90), 0, math.radians(-90)), materials=[m_grp])

    # ---------------- 看板(画像の読み込み条件の違い) ----------------
    sign_specs = [
        ("Sign_WebP", T["sign_webp"], "sign_webp", dict(must_texture=True, convert_to_png=True)),
        ("Sign_HDR", T["sign_hdr"], "sign_hdr", dict(must_texture=True, convert_to_png=True)),
        ("Sign_JP_Name", T["sign_jp"], "ロゴ 看板", dict(must_texture=True, name_note="日本語+空白のファイル名")),
        ("Sign_Found_Deep", T["logo_gold"], "logo_gold", dict(texture="logo_gold.png", search_found=True, note="//missing_here/ を指しているが assets/a/b/ にある")),
        ("Sign_Found_Parent", T["parent_banner"], "parent_banner", dict(texture="parent_banner.png", search_found=True, note="//textures/ を指しているが親フォルダにある")),
        ("Sign_Packed", T["poster_packed"], "poster_packed", dict(must_texture=True, packed=True)),
        ("Sign_Generated", T["uv_grid_generated"], "uv_grid_generated", dict(must_texture=True, generated=True)),
        ("Sign_Ghost", T["ghost"], "ghost_texture", dict(grey_ok=True, expect_manual=True, texture=None, note="どこにも無い画像: 単色 + 手作業が必要の一覧に出る")),
    ]
    signs_parent = L.add_empty("Signs_Row", c_signs)
    for i, (mn, img, _stem, kw) in enumerate(sign_specs):
        mm = L.mat_image(mn, img, roughness=0.6)
        base = dict(kind=None, baked=False, alpha_mode="OPAQUE", soft_kind=True)
        base.update(kw)
        src_name = {"sign_webp": os.path.basename(T["sign_webp"].filepath), "sign_hdr": "sign_hdr.hdr", "ロゴ 看板": "ロゴ 看板.png", "logo_gold": "logo_gold.png",
                    "parent_banner": "parent_banner.png", "poster_packed": "poster_packed.png", "uv_grid_generated": "uv_grid_generated.png"}.get(_stem)
        if src_name and "image_src" not in base:
            base["image_src"] = src_name
        intent(mm, **base)
        if kw.get("expect_manual"):
            M["expect_manual"].append(mn)
        L.add_obj(mn, L.mesh_grid(mn, 1.6, 1.0, 1, 1), c_signs, loc=(-8.0 + 2.2 * i, 7.0, 2.0), rot=(math.radians(90), 0, 0), materials=[mm], parent=signs_parent)
    m_gold = intent(L.mat_flat("Text_Gold", (1.0, 0.78, 0.2), roughness=0.25, metallic=1.0), kind="FLAT", baked=False, flat_color=(1.0, 0.78, 0.2), alpha_mode="OPAQUE")
    L.add_text("Text_LIVE", "LIVE 2026", c_signs, size=1.4, extrude=0.12, materials=[m_gold], loc=(0.0, 6.8, 8.0), rot=(math.radians(90), 0, 0))
    L.add_text("Text_日本語_ツアー", "ツアー", c_signs, size=1.0, extrude=0.08, materials=[m_gold], loc=(-9.0, 6.8, 8.2), rot=(math.radians(90), 0, 0))
    # 複数UV: 2本目のUVを使う画像
    mu = L.mat_image("Sign_UV2", T["uv2_marker"], uv_map="UVMap2")
    intent(mu, kind="SIMPLE_IMAGE", texture="uv2_marker.png", baked=False, alpha_mode="OPAQUE", uv_u_range=[0.5, 1.0], uv_first="UVMap2",
           note="2本目のUVを使う画像: 先頭UVとして書かれていること")
    ume = L.mesh_grid("Sign_UV2", 1.6, 1.0, 1, 1)
    uv1 = ume.uv_layers[0]
    uv2 = ume.uv_layers.new(name="UVMap2")
    for li in range(len(ume.loops)):
        u0, v0 = uv1.data[li].uv
        uv1.data[li].uv = (u0 * 0.5, v0)
        uv2.data[li].uv = (0.5 + u0 * 0.5, v0)
    L.add_obj("Sign_UV2", ume, c_signs, loc=(10.0, 7.0, 2.0), rot=(math.radians(90), 0, 0), materials=[mu])
    # 名前のテスト: PMXに書けない文字 / 長い名前
    mn_ = intent(L.mat_flat("素材_星★ハート♥", (0.9, 0.4, 0.7)), kind="FLAT", baked=False, flat_color=(0.9, 0.4, 0.7), alpha_mode="OPAQUE")
    L.add_obj("Banner_한글_😀", L.mesh_from_bm("BannerKR", L.bm_cube((1.0, 0.05, 1.0))), c_signs, loc=(12.0, 5.0, 1.0), materials=[mn_])
    L.add_obj("Lamp_😀_Unicode_Test", L.mesh_from_bm("LampEmoji", L.bm_cube((0.3, 0.3, 0.3))), c_signs, loc=(12.0, 4.0, 1.0), materials=[mn_])
    M["names"] = {
        "long_same_prefix": ["Truss_Segment_Long_A", "Truss_Segment_Long_B", "Truss_Segment_Long_C"],
        "japanese_over_15bytes": ["メインスクリーン左", "照明リグ_サイド", "Text_日本語_ツアー"],
        "not_cp932": ["Banner_한글_😀", "Lamp_😀_Unicode_Test"],
    }

    # ---------------- ドラムセット(空オブジェクトの子孫 + プロシージャル) ----------------
    m_drum = intent(L.mat_procedural("Drum_Wrap", "voronoi"), kind="COMPLEX", baked=True, must_texture=True, alpha_mode="OPAQUE")
    m_cym = intent(L.mat_procedural("Cymbal_Brass", "brushed", metallic=1.0, roughness=0.3), kind="COMPLEX", baked=True, must_texture=True, alpha_mode="OPAQUE")
    m_chr2 = intent(L.mat_flat("Hardware_Chrome", (0.7, 0.7, 0.75), roughness=0.1, metallic=1.0), kind="FLAT", baked=False, flat_color=(0.7, 0.7, 0.75), alpha_mode="OPAQUE")
    kit = L.add_empty("Drum_Kit", c_band, loc=(0.0, 4.5, 1.0), rot=(0, 0, math.radians(15)), scale=(1.0, 1.0, 1.0))
    for nm, loc, rad, dep, rot in (("Kick", (0, 0, 0.1), 0.45, 0.5, (math.radians(90), 0, 0)), ("Snare", (-0.7, -0.7, 0.55), 0.2, 0.18, (0, 0, 0)),
                                    ("Tom_1", (-0.3, -0.2, 0.9), 0.17, 0.2, (0, 0, 0)), ("Tom_2", (0.3, -0.2, 0.9), 0.18, 0.2, (0, 0, 0)), ("Floor_Tom", (0.9, -0.5, 0.45), 0.25, 0.4, (0, 0, 0))):
        L.add_obj(f"Drum_{nm}", L.mesh_from_bm(f"Drum{nm}", L.bm_cylinder(rad, dep, 32, rings=2)), c_band, loc=loc, rot=rot, parent=kit, materials=[m_drum])
    hat = L.add_empty("Cymbal_Stand_Group", c_band, loc=(-1.2, -0.2, 0.0), rot=(0, 0, math.radians(-10)), parent=kit)    # 入れ子の空オブジェクト
    for nm, loc, rad in (("Hi_Hat", (0, 0, 1.0), 0.18), ("Crash", (0.6, 0.0, 1.5), 0.25), ("Ride", (2.2, 0.0, 1.4), 0.27)):
        L.add_obj(f"Cymbal_{nm}", L.mesh_from_bm(f"Cym{nm}", L.bm_cylinder(rad, 0.01, 40, rings=1)), c_band, loc=loc, parent=hat, materials=[m_cym])
        L.add_obj(f"Cymbal_Pole_{nm}", L.mesh_from_bm(f"Pole{nm}", L.bm_cylinder(0.015, loc[2], 8, rings=1)), c_band, loc=(loc[0], loc[1], loc[2] / 2), parent=hat, materials=[m_chr2])
    L.add_obj("Drum_Stool", L.mesh_from_bm("Stool", L.bm_cylinder(0.18, 0.1, 24, rings=1)), c_band, loc=(0, -1.6, -0.5), parent=kit, materials=[m_chr2])

    # ---------------- 頂点カラーの装飾(ピラー) ----------------
    for i in range(8):
        rgb_a = (RNG.random(), RNG.random(), RNG.random())
        rgb_b = (RNG.random(), RNG.random(), RNG.random())
        pm = L.mesh_from_bm(f"Pillar{i}", L.bm_cylinder(0.22, 4.0, 24, rings=8))
        L.shade_smooth(pm)
        L.add_vertex_color(pm, "Col", lambda co, a=rgb_a, b=rgb_b: np.concatenate(
            [np.array(a, dtype=np.float32)[None, :] * (1 - ((co[:, 2:3] + 2.0) / 4.0)) + np.array(b, dtype=np.float32)[None, :] * ((co[:, 2:3] + 2.0) / 4.0), np.ones((len(co), 1), dtype=np.float32)], axis=1))
        mv = intent(L.mat_vertex_color(f"Pillar_Neon_{chr(65 + i)}", "Col", emission=True), kind="COMPLEX", baked=True, must_texture=True, alpha_mode="OPAQUE")
        L.add_obj(f"Pillar_Neon_{chr(65 + i)}", pm, c_decor, loc=(-10.5 + 3.0 * i, -9.5, 2.0), materials=[mv])
    # 複数材質の1オブジェクト(面ごとに材質が違う)
    m_pb = intent(L.mat_image("Pil_Body", T["pillar_body"], roughness=0.5), kind="SIMPLE_IMAGE", texture="pillar_body.png", baked=False, alpha_mode="OPAQUE")
    m_pt = intent(L.mat_flat("Pil_Trim", (0.7, 0.55, 0.2), roughness=0.3, metallic=1.0), kind="FLAT", baked=False, flat_color=(0.7, 0.55, 0.2), alpha_mode="OPAQUE")
    m_pl = intent(L.mat_emission_flat("Pil_Light", (0.2, 1.0, 0.4), 4.0), kind="FLAT", baked=False, flat_color=(0.2, 1.0, 0.4), alpha_mode="OPAQUE", soft_kind=True)
    mp_me = L.mesh_from_bm("PillarMulti", L.bm_cylinder(0.3, 3.0, 20, rings=6))
    for m in (m_pb, m_pt, m_pl):
        mp_me.materials.append(m)
    zs = np.array([p.center.z for p in mp_me.polygons])
    for p, z in zip(mp_me.polygons, zs):
        p.material_index = 0 if -1.0 < z < 1.0 else (1 if abs(z) >= 1.3 else 2)
    L.add_obj("Pillar_Multi", mp_me, c_decor, loc=(13.8, -9.5, 1.5))

    # ---------------- 小物群(空オブジェクトの下にまとめる) ----------------
    props = L.add_empty("Props", c_props, loc=(-5.0, 8.5, 0.0))
    m_barrel = intent(L.mat_flat("Barrel_Red", (0.6, 0.05, 0.04), roughness=0.4, metallic=0.5), kind="FLAT", baked=False, flat_color=(0.6, 0.05, 0.04), alpha_mode="OPAQUE")
    m_crate = intent(L.mat_image("Crate_Wood", T["crate_wood"], roughness=0.8), kind="SIMPLE_IMAGE", texture="crate_wood.png", baked=False, alpha_mode="OPAQUE")
    m_case = intent(L.mat_flat("Case_Black", (0.02, 0.02, 0.02), roughness=0.5), kind="FLAT", baked=False, flat_color=(0.02, 0.02, 0.02), alpha_mode="OPAQUE")
    barrel_mesh = L.mesh_from_bm("BarrelMesh", L.bm_cylinder(0.3, 0.9, 48, rings=6))
    L.shade_smooth(barrel_mesh)
    barrel_mesh.materials.append(m_barrel)
    crate_mesh = L.mesh_from_bm("CrateMesh", L.bm_cube((0.7, 0.7, 0.7), (0, 0, 0.35)))
    crate_mesh.materials.append(m_crate)
    sub = L.add_empty("Props_Backstage", c_props, loc=(4.0, 0, 0), rot=(0, 0, math.radians(15)), scale=(1.0, 1.0, 1.0), parent=props)
    for i in range(10):
        L.add_obj(f"Barrel_{i + 1:02d}", barrel_mesh, c_props, loc=(0.9 * (i % 5), 0.9 * (i // 5), 0.45), parent=props)
    for i in range(10):
        L.add_obj(f"Crate_{i + 1:02d}", crate_mesh, c_props, loc=(0.9 * (i % 5), 0.9 * (i // 5), 0.0), rot=(0, 0, math.radians(7 * i)), parent=sub)
    for i in range(6):
        L.add_obj(f"Case_{i + 1}", L.mesh_from_bm(f"Case{i}", L.bm_cube((0.9, 0.35, 0.3), (0, 0, 0.15))), c_props, loc=(0.0, 3.0 + 0.5 * i, 0.0 + 0.3 * (i % 2)), parent=sub, materials=[m_case])
    for i in range(6):
        stand = L.add_empty(f"Mic_Stand_{i + 1}", c_props, loc=(-1.0 + 2.2 * i, -11.5, 0.0), parent=props)
        L.add_obj(f"Mic_Pole_{i + 1}", L.mesh_from_bm(f"MicPole{i}", L.bm_cylinder(0.02, 1.5, 8, rings=1)), c_props, loc=(0, 0, 0.75), parent=stand, materials=[m_chr2])
        L.add_obj(f"Mic_Head_{i + 1}", L.mesh_from_bm(f"MicHead{i}", L.bm_sphere(0.05, 12, 8)), c_props, loc=(0, 0, 1.55), parent=stand, materials=[m_case])

    # ---------------- メタボール / パーティクル ----------------
    m_orb = intent(L.mat_flat("Orb_Mirror", (0.9, 0.9, 0.95), roughness=0.02, metallic=1.0), kind="FLAT", baked=False, flat_color=(0.9, 0.9, 0.95), alpha_mode="OPAQUE")
    mb = bpy.data.metaballs.new("Disco_Orb")
    mb.resolution = 0.25
    mb.render_resolution = 0.25
    el = mb.elements.new()
    el.co = (0, 0, 0)
    el.radius = 1.4
    el2 = mb.elements.new()
    el2.co = (0.9, 0.3, 0.2)
    el2.radius = 0.9
    mb.materials.append(m_orb)
    L.add_obj("Disco_Orb", mb, c_misc, loc=(0.0, 0.0, 7.0))
    # パーティクル: 紙吹雪(元の小片は非表示コレクションに置く)
    m_conf = intent(L.mat_flat("Confetti_Mat", (1.0, 0.8, 0.1), roughness=0.5, culling=False), kind="FLAT", baked=False, flat_color=(1.0, 0.8, 0.1), alpha_mode="OPAQUE", double_sided=True)
    piece = L.add_obj("Confetti_Piece", L.mesh_grid("ConfettiPiece", 0.12, 0.08, 1, 1), c_rig_parts, materials=[m_conf])
    emi = L.add_obj("Confetti_Emitter", L.mesh_grid("ConfettiEmitter", 10.0, 6.0, 2, 2), c_conf, loc=(0, 0.0, 6.0))
    emi.modifiers.new("Confetti", "PARTICLE_SYSTEM")
    ps = emi.particle_systems[0].settings
    ps.count = 80
    ps.frame_start = 1
    ps.frame_end = 1
    ps.lifetime = 5000
    ps.physics_type = "NO"
    ps.normal_factor = 0.0
    ps.render_type = "OBJECT"
    ps.instance_object = piece
    ps.particle_size = 1.0
    ps.size_random = 0.0
    ps.emit_from = "FACE"
    ps.use_rotations = True
    ps.rotation_mode = "NONE"
    ps.display_percentage = 100
    emi.particle_systems[0].seed = 7
    emi.data.materials.append(m_black)

    # ---------------- モディファイア類 ----------------
    m_sub = intent(L.mat_flat("Dome_Satin", (0.5, 0.5, 0.55), roughness=0.4), kind="FLAT", baked=False, flat_color=(0.5, 0.5, 0.55), alpha_mode="OPAQUE")
    dome = L.add_obj("Subsurf_Dome", L.mesh_from_bm("DomeBase", L.bm_cube((1.2, 1.2, 1.2), (0, 0, 0.6))), c_misc, loc=(8.0, -8.0, 0.0), materials=[m_sub])
    ss = dome.modifiers.new("Subsurf", "SUBSURF")
    ss.levels = 2
    ss.render_levels = 2
    L.shade_smooth(dome.data)
    sol = L.add_obj("Solidify_Panel", L.mesh_grid("SolidPanel", 2.0, 2.0, 4, 4), c_misc, loc=(-8.0, -8.0, 1.0), rot=(math.radians(90), 0, 0), materials=[m_sub])
    so = sol.modifiers.new("Solidify", "SOLIDIFY")
    so.thickness = 0.2

    # ---------------- 変形・特殊な付き方(アーマチュア / シェイプキー / UV無し / スロットのオブジェクト側リンク / 面インスタンス) ----------------
    # アーマチュアで曲げたメッシュ(親がアーマチュア。ポーズ後の形が出力される)
    arm_data = bpy.data.armatures.new("BannerRig")
    arm_obj = bpy.data.objects.new("Banner_Rig", arm_data)
    c_banners.objects.link(arm_obj)
    arm_obj.location = (9.0, -8.5, 0.0)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    b0 = arm_data.edit_bones.new("b0")
    b0.head, b0.tail = (0, 0, 0), (0, 0, 1)
    b1 = arm_data.edit_bones.new("b1")
    b1.head, b1.tail = (0, 0, 1), (0, 0, 2)
    b1.parent = b0
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_obj.pose.bones["b1"].rotation_mode = "XYZ"
    arm_obj.pose.bones["b1"].rotation_euler = (0.7, 0.0, 0.0)
    arm_obj.select_set(False)
    m_rig = intent(L.mat_flat("Rig_Pole_Mat", (0.2, 0.6, 0.9), roughness=0.5), kind="FLAT", baked=False, flat_color=(0.2, 0.6, 0.9), alpha_mode="OPAQUE")
    rig_me = L.mesh_from_bm("RigPole", L.bm_cylinder(0.15, 2.0, 12, rings=8, offset=(0, 0, 1.0)))
    rig_me.materials.append(m_rig)
    rig_obj = L.add_obj("Banner_Rig_Pole", rig_me, c_banners, parent=arm_obj)
    vg0, vg1 = rig_obj.vertex_groups.new(name="b0"), rig_obj.vertex_groups.new(name="b1")
    for v in rig_me.vertices:
        (vg0 if v.co.z < 1.0 else vg1).add([v.index], 1.0, "REPLACE")
    am = rig_obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm_obj
    # シェイプキーで膨らませたバルーン(値1.0 → 膨らんだ形が出力される)
    m_bal = intent(L.mat_flat("Balloon_Red", (0.9, 0.1, 0.1), roughness=0.3), kind="FLAT", baked=False, flat_color=(0.9, 0.1, 0.1), alpha_mode="OPAQUE")
    bal_me = L.mesh_from_bm("Balloon", L.bm_sphere(0.5, 24, 12))
    bal_me.materials.append(m_bal)
    bal = L.add_obj("Balloon_ShapeKey", bal_me, c_misc, loc=(7.0, -8.5, 3.0))
    bal.shape_key_add(name="Basis")
    sk = bal.shape_key_add(name="Inflate")
    for d in sk.data:
        d.co = d.co * 1.6
    sk.value = 1.0
    # UV を持たないメッシュ + 画像(UVが無いと画像が貼れない: クラッシュせず、画像は付くこと)
    import bmesh as _bm
    nbm = _bm.new()
    _bm.ops.create_cube(nbm, size=1.0)
    nuv_me = L.mesh_from_bm("NoUVBox", nbm)
    m_nouv = intent(L.mat_image("Sign_NoUV", T["poster_b"], roughness=0.6), kind="SIMPLE_IMAGE", texture="poster_b.png", baked=False, alpha_mode="OPAQUE", soft_kind=True,
                    note="UVマップが無いメッシュ。見た目は壊れてもよいが、画像は付き、クラッシュしない")
    nuv_me.materials.append(m_nouv)
    L.add_obj("Sign_NoUV_Box", nuv_me, c_signs, loc=(13.5, 2.0, 0.5))
    # スロットのオブジェクト側リンク(メッシュに付いた材質ではなく、オブジェクトに付けた材質が見えている)
    ov_me = L.mesh_from_bm("SlotOverrideBox", L.bm_cube((0.7, 0.7, 0.7), (0, 0, 0.35)))
    ov_me.materials.append(m_case)
    ov = L.add_obj("Slot_Override_Box", ov_me, c_props, loc=(13.5, 4.0, 0.0))
    ov.material_slots[0].link = "OBJECT"
    ov.material_slots[0].material = m_crate
    # 面インスタンス(親の各面に子オブジェクトを並べる古い仕組み)
    df_me = L.mesh_grid("DupliFrame", 2.0, 2.0, 2, 2)
    df_me.materials.append(m_black)
    df = L.add_obj("Dupli_Frame", df_me, c_misc, loc=(-12.5, -2.0, 1.2), rot=(math.radians(90), 0, 0))
    df.instance_type = "FACES"
    df.show_instancer_for_viewport = True
    df.show_instancer_for_render = True
    dchild_me = L.mesh_from_bm("DupliChild", L.bm_cube((0.3, 0.3, 0.3)))
    dchild_me.materials.append(m_chr2)
    L.add_obj("Dupli_Child", dchild_me, c_misc, parent=df)

    # ---------------- 材質無し / 材質スロットが空 ----------------
    L.add_curve("Cable_Bundle", [(-11, 5, 0.05), (-6, 5.5, 0.05), (-2, 4.5, 0.05)], c_misc, bevel=0.03, kind="BEZIER")     # 材質なしのカーブ
    L.add_obj("Spacer_Block", L.mesh_from_bm("Spacer", L.bm_cube((0.4, 0.4, 0.4), (0, 0, 0.2))), c_misc, loc=(11.5, -2.0, 0.0))      # スロットなし
    emp = L.mesh_from_bm("SpacerEmptySlot", L.bm_cube((0.4, 0.4, 0.4), (0, 0, 0.2)))
    emp.materials.append(None)
    L.add_obj("Spacer_EmptySlot", emp, c_misc, loc=(11.5, -3.0, 0.0))     # 空のスロット

    # ---------------- 隠した下書き(PMXに出てはいけない) ----------------
    m_d1 = L.mat_flat("Draft_Mat_Red", (1.0, 0.0, 0.0))
    m_d2 = L.mat_flat("Draft_Mat_Green", (0.0, 1.0, 0.0))
    m_d3 = L.mat_flat("Draft_Mat_Blue", (0.0, 0.0, 1.0))
    m_d4 = L.mat_flat("Draft_Mat_Yellow", (1.0, 1.0, 0.0))
    m_d5 = L.mat_flat("Draft_Mat_Magenta", (1.0, 0.0, 1.0))
    m_old = L.mat_flat("Old_Mat_Gray", (0.3, 0.3, 0.3))
    for mm in (m_d1, m_d2, m_d3, m_d4, m_d5, m_old):
        M["must_not_materials"].append(mm.name)
    d1 = L.add_obj("Draft_Layout_Box", L.mesh_from_bm("D1", L.bm_cube((2, 2, 2), (0, 0, 1))), c_misc, loc=(0, 0, 0), materials=[m_d1])
    d1.hide_set(True)
    hid(d1.name, ["hidden"])
    d2 = L.add_obj("Draft_Old_Stage", L.mesh_from_bm("D2", L.bm_cube((3, 3, 3), (0, 0, 1.5))), c_misc, loc=(3, 3, 0), materials=[m_d2])
    d2.hide_viewport = True
    hid(d2.name, ["hidden"])
    d3 = L.add_obj("Draft_Render_Off", L.mesh_from_bm("D3", L.bm_cube((1, 1, 1), (0, 0, 0.5))), c_misc, loc=(-3, 3, 0), materials=[m_d3])
    d3.hide_render = True
    hid(d3.name, ["render_disabled"])
    d4 = L.add_obj("Draft_All_Off", L.mesh_from_bm("D4", L.bm_cube((1, 1, 1), (0, 0, 0.5))), c_misc, loc=(-6, 3, 0), materials=[m_d1])
    d4.hide_viewport = True
    d4.hide_render = True
    d4.hide_set(True)
    hid(d4.name, ["hidden", "render_disabled"])
    d5 = L.add_obj("Draft_In_HiddenCollection", L.mesh_from_bm("D5", L.bm_cube((1, 1, 1), (0, 0, 0.5))), c_drafts, loc=(6, 3, 0), materials=[m_d4])
    hid(d5.name, ["hidden"])
    d6 = L.add_obj("Old_Stage_Mesh", L.mesh_from_bm("D6", L.bm_cube((5, 5, 5), (0, 0, 2.5))), c_old, loc=(0, 0, 0), materials=[m_old])
    d7 = L.add_obj("Old_Truss_Mesh", L.mesh_from_bm("D7", L.bm_cube((5, 1, 1), (0, 0, 0.5))), c_old, loc=(0, 3, 6), materials=[m_old])
    hid(d6.name, ["view_layer_excluded"])
    hid(d7.name, ["view_layer_excluded"])
    d8 = L.add_obj("Draft_Only_Draftmat_Child", L.mesh_from_bm("D8", L.bm_cube((1, 1, 1), (0, 0, 0.5))), c_misc, loc=(9, 3, 0), materials=[m_d5])
    d8.hide_set(True)
    hid(d8.name, ["hidden"])

    # ---------------- 環境(カメラ・太陽) ----------------
    cam, sun = L.add_camera_and_sun(c_misc)
    M["not_geometry"] += [cam.name, sun.name]
    w = bpy.data.worlds.new("TestWorld")
    bpy.context.scene.world = w
    if hasattr(w, "use_nodes"): w.use_nodes = True   # 6.0 で属性ごと削除予定

    # ---------------- ビューレイヤーの設定 ----------------
    vl = bpy.context.view_layer
    lc = L.find_layer_collection(vl.layer_collection, "Speaker_src")
    lc.exclude = True                       # スピーカーの元(コレクションインスタンスの中身)は表示から外す
    lc = L.find_layer_collection(vl.layer_collection, "Rig_Parts")
    lc.hide_viewport = True                 # 照明/紙吹雪の元もコレクション単位で隠す
    for coll_name, reason in (("Drafts", "hide"), ("Old_Version", "exclude")):
        lc = L.find_layer_collection(vl.layer_collection, coll_name)
        if reason == "hide":
            lc.hide_viewport = True
        else:
            lc.exclude = True
    # 元オブジェクト(隠されているが、インスタンス経由で見える)
    hid("Par_Proto", ["hidden"], "should")
    hid("Confetti_Piece", ["hidden"], "should")
    for nm in ("SpkCabinet", "SpkGrille", "SpkWoofer"):
        hid(nm, ["view_layer_excluded"], "should")

    bpy.context.view_layer.update()
    # 保存 → 相対パス化 → 再保存
    bpy.ops.wm.save_as_mainfile(filepath=BLEND)
    bpy.ops.file.make_paths_relative()
    bpy.ops.wm.save_as_mainfile(filepath=BLEND)

    dg = bpy.context.evaluated_depsgraph_get()
    verts = L.count_scene_vertices(dg)
    n_obj = len(bpy.data.objects)
    roots = [o for o in bpy.data.objects if o.parent is None and o.type in {"MESH", "CURVE", "FONT", "META", "SURFACE", "EMPTY"}]
    M["stats"] = {"objects": n_obj, "evaluated_mesh_vertices": verts, "top_level_geometry_or_empty_objects": len(roots)}
    with open(MANIFEST, "w", encoding="utf-8") as f:
        json.dump(M, f, ensure_ascii=False, indent=2)
    print(f"[make_realistic_stage] saved: {BLEND}")
    print(f"[make_realistic_stage] manifest: {MANIFEST}")
    print(f"[make_realistic_stage] objects={n_obj} evaluated_mesh_vertices={verts} top_level={len(roots)}")


main()
