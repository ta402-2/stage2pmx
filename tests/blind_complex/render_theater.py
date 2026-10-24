# -*- coding: utf-8 -*-
"""
render_theater.py -- theater.blend を開いたときのシーンのまま 960x540 で 1 枚レンダリングする
  <Blender> -b --factory-startup <theater.blend> -P render_theater.py -- <出力.png> [カメラ名] [engine: EEVEE|WORKBENCH]
EEVEE を先に試し、失敗したら Workbench (テクスチャ表示) にフォールバックする。
"""
import bpy, sys, os

argv = sys.argv
args = argv[argv.index("--") + 1:] if "--" in argv else []
out = os.path.abspath(args[0])
cam_name = args[1] if len(args) > 1 and args[1] not in ("-", "") else None
force = args[2].upper() if len(args) > 2 else None

sc = bpy.context.scene
print("render scene:", sc.name, "view_layer:", bpy.context.view_layer.name, "frame:", sc.frame_current)
if cam_name:
    sc.camera = bpy.data.objects[cam_name]
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 960, 540, 100
sc.render.image_settings.file_format = "PNG"
sc.render.filepath = out
items = sc.render.bl_rna.properties["engine"].enum_items.keys()


def do(engine):
    sc.render.engine = engine
    if engine.startswith("BLENDER_EEVEE"):
        try:
            sc.eevee.taa_render_samples = 24
        except Exception:
            pass
    if engine == "BLENDER_WORKBENCH":
        sh = sc.display.shading
        sh.light = "STUDIO"
        sh.color_type = "TEXTURE"
    # 複数のビューレイヤーを持つので、開いたときのレイヤー 1 枚だけを描く
    sc.render.use_single_layer = True
    bpy.ops.render.render(write_still=True, layer=bpy.context.view_layer.name)


engines = []
if force != "WORKBENCH":
    engines.append("BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in items else "BLENDER_EEVEE")
engines.append("BLENDER_WORKBENCH")
for e in engines:
    try:
        do(e)
        print("RENDERED with", e, "->", out)
        break
    except Exception as ex:
        print("engine failed", e, repr(ex))
