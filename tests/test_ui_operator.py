# -*- coding: utf-8 -*-
"""
test_ui_operator.py
--------------------
サイドバーの「PMXに変換」ボタン(bpy.ops.stage2pmx.convert)をバックグラウンドから
直接呼び出して確認するスクリプト。cli.py を直接呼ぶ経路とは違う、実際のUI操作の
経路(一時コピー上で処理し、開いているファイルは変更しない)を検証する。

確認する内容:
    1. オペレーターが正常終了する(result == {'FINISHED'})
    2. PMXが「開いていた.blendと同じ名前」で書き出される
       (内部で一時コピー"work.blend"を作って処理するが、それがそのままPMX名や
        MMDモデル名に漏れ出て"work.pmx"になってしまわないか、という回帰テスト)
    3. 元の.blendファイルが一切変更されていない(更新日時・SHA256ハッシュが実行前後で同じ)

使い方:
    "/Applications/Blender.app/Contents/MacOS/Blender" -b --factory-startup \
        -P "<このファイル>" -- <検証用.blendのパス> <出力先ディレクトリ>

    (S2P_MMD_TOOLS_PATH環境変数でMMD Toolsの開発パスを指定しておくこと)

終了コード: 0=OK, 1=NG
"""

import hashlib
import importlib
import os
import sys

import bpy

_THIS_FILE = os.path.abspath(__file__)
_TESTS_DIR = os.path.dirname(_THIS_FILE)
_STAGE2PMX_DIR = os.path.join(os.path.dirname(_TESTS_DIR), "stage2pmx")
_PKG_PARENT = os.path.dirname(_STAGE2PMX_DIR)


def _get_args():
    argv = sys.argv
    if "--" in argv:
        idx = argv.index("--")
        rest = argv[idx + 1:]
    else:
        rest = []
    if len(rest) < 2:
        raise SystemExit("引数が足りません: -- <検証用.blendのパス> <出力先ディレクトリ>")
    return os.path.abspath(rest[0]), os.path.abspath(rest[1])


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    blend_path, out_dir = _get_args()
    os.makedirs(out_dir, exist_ok=True)

    if _PKG_PARENT not in sys.path:
        sys.path.insert(0, _PKG_PARENT)
    s2p = importlib.import_module("stage2pmx")
    if "stage2pmx" not in sys.modules:
        sys.modules["stage2pmx"] = s2p
    if not hasattr(bpy.types, "STAGE2PMX_OT_convert"):
        s2p.register()

    mtime_before = os.path.getmtime(blend_path)
    hash_before = _sha256(blend_path)

    bpy.ops.wm.open_mainfile(filepath=blend_path)

    scene = bpy.context.scene
    scene.stage2pmx.out_dir = out_dir
    scene.stage2pmx.include_hidden = False
    scene.stage2pmx.bake_textures = True
    scene.stage2pmx.bake_size = 256  # 疎通確認用なので小さくして高速化
    scene.stage2pmx.part_bones = False
    scene.stage2pmx.scale = 12.5

    print("[test_ui_operator] bpy.ops.stage2pmx.convert() を呼び出します...")
    result = bpy.ops.stage2pmx.convert()
    print(f"[test_ui_operator] operator result = {result}")

    ok = True

    if result != {"FINISHED"}:
        print("[test_ui_operator][NG] オペレーターがFINISHEDを返しませんでした")
        ok = False

    model_name = os.path.splitext(os.path.basename(blend_path))[0]
    expected_pmx = os.path.join(out_dir, model_name + ".pmx")
    if os.path.isfile(expected_pmx):
        print(f"[test_ui_operator][OK] PMXが期待通りの名前で生成されました: {expected_pmx}")
    else:
        print(f"[test_ui_operator][NG] 期待したPMXが見つかりません: {expected_pmx}")
        found = [f for f in os.listdir(out_dir) if f.lower().endswith(".pmx")]
        print(f"  (出力フォルダ内の.pmx: {found})")
        ok = False

    mtime_after = os.path.getmtime(blend_path)
    hash_after = _sha256(blend_path)
    if mtime_before == mtime_after and hash_before == hash_after:
        print("[test_ui_operator][OK] 元の.blendは変更されていません(更新日時・ハッシュ一致)")
    else:
        print(
            "[test_ui_operator][NG] 元の.blendが変更されています: "
            f"mtime {mtime_before}->{mtime_after}, hash {hash_before[:12]}->{hash_after[:12]}"
        )
        ok = False

    print(f"[test_ui_operator] {'ALL OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
