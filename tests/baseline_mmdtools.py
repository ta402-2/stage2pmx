"""
「MMD Toolsをそのまま使っただけ」の比較用ベースラインを作るスクリプト。

手順:
    1. test_stage.blend を開く
    2. mmd_tools.create_mmd_model_root_object でMMDモデルの器(ルート+アーマチュア)を作る
    3. シーン内の全メッシュを選択し、アクティブオブジェクトをアーマチュアにして
       mmd_tools.attach_meshes を実行(= 画面上で「見えている」ものだけが子になる)
    4. mmd_tools.export_pmx を既定値のまま実行してPMXを書き出す

ここでは材質変換(Convert to MMD Model / Convert Materials)は一切行わない。
これが expected.json の "mmdtools_baseline" が前提にしている手順そのもの。

実行方法 (Blenderの設定を汚さないので必ず --factory-startup を付ける):
    "/Applications/Blender.app/Contents/MacOS/Blender" -b --factory-startup \
        -P "<このファイル>" -- <test_stage.blendのパス> <出力先ディレクトリ>

出力:
    <出力先ディレクトリ>/baseline.pmx
    <出力先ディレクトリ>/baseline.log (任意、stdoutにも同じ内容を出す)
"""

import os
import sys
import types

import bpy

# ---------------------------------------------------------------------------
# MMD Tools をインストールせずに読み込む(開発中のソースをそのまま使う)
# ---------------------------------------------------------------------------

# 作業場所は S2P_SCRATCH(未指定なら一時フォルダの s2p_scratch/)。MMD Tools のソースの場所は S2P_MMD_TOOLS_PATH で変えられる
_SCRATCH = os.environ.get("S2P_SCRATCH") or os.path.join(os.environ.get("TMPDIR") or "/tmp", "s2p_scratch")
MMD_TOOLS_PARENT_DIR = os.environ.get("S2P_MMD_TOOLS_PATH") or os.path.join(_SCRATCH, "blender_mmd_tools")


def _install_opencc_stub():
    if "opencc" in sys.modules:
        return
    op = types.ModuleType("opencc")
    op.OpenCC = lambda *a, **k: None
    sys.modules["opencc"] = op


def load_mmd_tools():
    _install_opencc_stub()
    if MMD_TOOLS_PARENT_DIR not in sys.path:
        sys.path.insert(0, MMD_TOOLS_PARENT_DIR)
    import mmd_tools  # noqa: PLC0415

    if "mmd_tools" in bpy.context.preferences.addons:
        return mmd_tools
    mmd_tools.register()
    return mmd_tools


# ---------------------------------------------------------------------------
# 引数処理
# ---------------------------------------------------------------------------

def _get_args():
    argv = sys.argv
    if "--" in argv:
        idx = argv.index("--")
        rest = argv[idx + 1 :]
    else:
        rest = []
    if len(rest) < 2:
        raise SystemExit(
            "引数が足りません: -- <test_stage.blendのパス> <出力先ディレクトリ>"
        )
    return os.path.abspath(rest[0]), os.path.abspath(rest[1])


BLEND_PATH, OUTPUT_DIR = _get_args()
os.makedirs(OUTPUT_DIR, exist_ok=True)
PMX_PATH = os.path.join(OUTPUT_DIR, "baseline.pmx")


def log(msg: str) -> None:
    print(f"[baseline_mmdtools] {msg}")


def main():
    load_mmd_tools()

    bpy.ops.wm.open_mainfile(filepath=BLEND_PATH)
    bpy.context.view_layer.update()

    # --- 1. MMDモデルの器を作る ---
    bpy.ops.mmd_tools.create_mmd_model_root_object(
        name_j="BaselineModel", name_e="BaselineModel"
    )
    root_object = bpy.context.active_object
    # create_mmd_model_root_object 実行直後はルート空オブジェクトがアクティブになる
    from mmd_tools.core.model import FnModel  # noqa: PLC0415

    if not FnModel.is_root_object(root_object):
        root_object = FnModel.find_root_object(root_object)
    armature_object = FnModel.find_armature_object(root_object)
    log(f"root={root_object.name} armature={armature_object.name}")

    # --- 2. シーン内の全メッシュを選択し、アーマチュアをアクティブにして attach_meshes ---
    bpy.ops.object.select_all(action="DESELECT")
    view_layer_object_names = {o.name for o in bpy.context.view_layer.objects}
    mesh_objects = [
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and o.name in view_layer_object_names
    ]
    for o in mesh_objects:
        o.select_set(True)
    armature_object.select_set(True)
    bpy.context.view_layer.objects.active = armature_object

    visible_before = [o.name for o in bpy.context.visible_objects if o.type == "MESH"]
    log(f"attach前のvisible_objects(MESH)数={len(visible_before)}: {visible_before}")

    bpy.ops.mmd_tools.attach_meshes()

    attached = [o.name for o in FnModel.iterate_mesh_objects(root_object)]
    log(f"attach後にiterate_mesh_objectsで拾われたメッシュ数={len(attached)}: {attached}")

    # --- 3. 選択してexport_pmx(アクティブオブジェクト=アーマチュア、選択済み) ---
    bpy.ops.object.select_all(action="DESELECT")
    armature_object.select_set(True)
    bpy.context.view_layer.objects.active = armature_object

    result = bpy.ops.mmd_tools.export_pmx(
        filepath=PMX_PATH,
        scale=12.5,
        copy_textures_mode="SKIP_EXISTING",
        visible_meshes_only=False,
        sort_materials=False,
        disable_specular=False,
        fix_bone_order=True,
    )
    log(f"export_pmx result={result}")

    if not os.path.exists(PMX_PATH):
        raise RuntimeError(f"PMXが書き出されませんでした: {PMX_PATH}")
    log(f"saved: {PMX_PATH}")


if __name__ == "__main__":
    main()
