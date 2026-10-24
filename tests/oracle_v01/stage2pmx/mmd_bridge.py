# -*- coding: utf-8 -*-
"""
mmd_bridge.py
-------------
MMD Tools アドオンの検出・有効化・呼び出し・PMX読み戻しをまとめたモジュール。
stage2pmx 自体は PMX を書き出さない。すべて MMD Tools (bpy.ops.mmd_tools.*) に委ねる。
"""

import importlib
import os
import sys
import types

import bpy


def _stub_opencc_if_missing():
    """MMD Tools は中国語簡体字/繁体字変換に 'opencc' を使うモジュールがあるが、
    任意依存(無くても動く)。開発環境に入っていない場合はダミーを差し込んで
    import エラーを避ける。"""
    if "opencc" in sys.modules:
        return
    try:
        import opencc  # noqa: F401
        return
    except Exception:  # noqa: BLE001
        pass
    stub = types.ModuleType("opencc")
    stub.OpenCC = lambda *a, **k: None
    sys.modules["opencc"] = stub


def find_mmd_tools_module_name():
    """既に有効化されている MMD Tools のモジュール名を探す。
    通常インストール: 'mmd_tools'
    Extension としてインストール: 'bl_ext.<repo>.mmd_tools' のような名前になる。"""
    for name in list(sys.modules.keys()):
        if name.split(".")[-1] == "mmd_tools" and hasattr(sys.modules[name], "register"):
            # core/operators 等のサブモジュールを拾わないように register を持つものだけ
            if hasattr(sys.modules[name], "bl_info") or hasattr(sys.modules[name], "register"):
                return name
    for key in bpy.context.preferences.addons.keys():
        if key.split(".")[-1] == "mmd_tools":
            return key
    return None


def addon_installed_in_preferences():
    """親プロセス(実際にBlenderを操作しているプロセス)の環境設定(プリファレンス)に、
    MMD Toolsがアドオン/拡張機能として登録されているかどうか。
    開発用の S2P_MMD_TOOLS_PATH 経由の読み込みはここでは判定しない(呼び出し側で別途見る)。"""
    try:
        for key in bpy.context.preferences.addons.keys():
            if key.split(".")[-1] == "mmd_tools":
                return True
    except Exception:  # noqa: BLE001
        pass
    return False


def is_available():
    # 注意: bpy.ops.<category> は未登録のカテゴリ名でも属性アクセス自体は常に成功し、
    # hasattr() では判定できない(呼び出した時に初めて失敗する)。
    # 実際に登録されているかどうかは dir() の中身で判定する必要がある。
    try:
        return "export_pmx" in dir(bpy.ops.mmd_tools)
    except AttributeError:
        return False


def ensure_mmd_tools(dev_path=None, warnings=None):
    """MMD Tools を使えるようにする。
    1. 既に有効なら何もしない
    2. dev_path (環境変数 S2P_MMD_TOOLS_PATH) が指定されていれば、そこから
       開発時の手順で import & register する(インストールしない)
    3. それ以外は addon_utils で、末尾が 'mmd_tools' のアドオン/エクステンションを探して有効化する
    戻り値: モジュール名 (str) または None
    """
    if warnings is None:
        warnings = []

    if is_available():
        return find_mmd_tools_module_name()

    if dev_path:
        _stub_opencc_if_missing()
        if dev_path not in sys.path:
            sys.path.insert(0, dev_path)
        try:
            import mmd_tools  # type: ignore
            mmd_tools.register()
            return "mmd_tools"
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"S2P_MMD_TOOLS_PATH からの読み込みに失敗しました: {exc}")

    import addon_utils

    candidates = []
    for mod in addon_utils.modules():
        name = mod.__name__
        if name.split(".")[-1] == "mmd_tools":
            candidates.append(name)

    for name in candidates:
        try:
            addon_utils.enable(name, default_set=True, persistent=False)
            if is_available():
                return name
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"MMD Tools ('{name}') の有効化に失敗しました: {exc}")

    if not candidates:
        # 初心者向けの案内(インストール手順)は、ここではなく親プロセス側
        # (__init__.pyのconvertオペレーター)が子プロセスを起動する前に出す。
        # ここに届く頃には手遅れ(既にバックグラウンドBlenderが起動済み)なので、
        # 開発者向けの短いメッセージのみ出す。
        warnings.append(
            "MMD Tools アドオンが見つかりません。Blenderにインストール・有効化されているか、"
            "開発用に環境変数 S2P_MMD_TOOLS_PATH でソースパスを指定してください。"
        )
    return None


def get_pmx_module():
    """mmd_tools.core.pmx モジュール(PMX読み書き用)を、インストール形態に関わらず取得する。"""
    name = find_mmd_tools_module_name()
    if name is None:
        return None
    try:
        return importlib.import_module(name + ".core.pmx")
    except Exception:  # noqa: BLE001
        return None


def create_mmd_root(name_j, scale=0.08):
    """core.model.Model.create を直接呼び、MMDルート+アーマチュア(+全ての親ボーン)を作る。
    operators.model.CreateMMDModelRoot オペレーターと同じ処理を関数として呼ぶ版。"""
    mod_name = find_mmd_tools_module_name()
    core_model = importlib.import_module(mod_name + ".core.model")
    rig = core_model.Model.create(name_j, name_j, scale, add_root_bone=True)
    return rig.rootObject(), rig.armature()


def export_pmx(context, filepath, root_obj, scale):
    """bpy.ops.mmd_tools.export_pmx を正しいコンテキストで呼ぶ。

    注意: エクスポータ内部の fix_bone_order 等は bpy.ops.object.mode_set(mode='EDIT')
    を「現在のアクティブオブジェクト」に対して呼ぶ。アクティブオブジェクトが
    MMDルート(EMPTY)のままだとEDITモードに入れずエラーになるため、
    アクティブオブジェクトは必ずアーマチュアにする(ルートは選択だけしておけばpollは通る)。
    """
    armature = next((c for c in root_obj.children if c.type == "ARMATURE"), root_obj)

    for o in context.selected_objects:
        o.select_set(False)
    root_obj.select_set(True)
    armature.select_set(True)
    context.view_layer.objects.active = armature

    override_args = dict(
        filepath=filepath,
        scale=scale,
        copy_textures_mode="OVERWRITE",
        sort_materials=False,
        # True にして、非表示のまま親子付けだけアーマチュア配下に巻き込まれた
        # オブジェクト(対象外のオブジェクトの、表示中の対象オブジェクトの子になって
        # いた非表示の子)がPMXに漏れないようにする。変換対象(targets)は
        # run() 側で既に表示状態に戻してあるので、この設定で対象が消えることはない。
        visible_meshes_only=True,
        fix_bone_order=True,
    )
    if hasattr(bpy.context, "temp_override"):
        with bpy.context.temp_override(
            active_object=armature,
            selected_objects=[root_obj, armature],
            view_layer=context.view_layer,
            scene=context.scene,
        ):
            result = bpy.ops.mmd_tools.export_pmx(**override_args)
    else:  # Blender < 3.2 フォールバック(通常この構成では使わない)
        result = bpy.ops.mmd_tools.export_pmx(**override_args)
    return result


def read_back_pmx(filepath):
    """書き出したPMXを読み戻し、簡易的な検証データを返す。"""
    pmx_mod = get_pmx_module()
    if pmx_mod is None:
        return None, "PMX読み戻し用モジュールが見つかりませんでした"
    try:
        model = pmx_mod.load(filepath)
    except Exception as exc:  # noqa: BLE001
        return None, f"PMX読み戻しに失敗しました: {exc}"

    out_dir = os.path.dirname(filepath)
    textures = []
    for tex in model.textures:
        path = tex.path
        abs_path = path if os.path.isabs(path) else os.path.join(out_dir, path)
        textures.append({"path": path, "exists": os.path.isfile(abs_path)})

    data = {
        "vertex_count": len(model.vertices),
        "material_count": len(model.materials),
        "material_names": [m.name for m in model.materials],
        "bone_count": len(model.bones),
        "textures": textures,
    }
    return data, None
