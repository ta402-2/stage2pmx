# -*- coding: utf-8 -*-
"""render_festival.py -- re-opens <folder>/festival.blend and renders each camera in the file once (960x540).
   <Blender> -b --factory-startup -P render_festival.py -- <folder> [WORKBENCH|EEVEE] [camera_name ...]
   The first rendered image is the active camera -> <folder>/render.png ; others -> <folder>/render_<camera>.png"""
import bpy, os, sys, time, math
from mathutils import Vector
args = sys.argv[sys.argv.index('--') + 1:]
folder = os.path.abspath(args[0])
engine_arg = args[1].upper() if len(args) > 1 else 'EEVEE'
cams = args[2:]
bpy.ops.wm.open_mainfile(filepath=os.path.join(folder, 'festival.blend'))
scn = bpy.context.scene
v5 = bpy.app.version[0] >= 5
if engine_arg.startswith('WORK'):
    scn.render.engine = 'BLENDER_WORKBENCH'
    scn.display.shading.light = 'STUDIO'
    scn.display.shading.color_type = 'TEXTURE'
    scn.display.render_aa = '8'
else:
    scn.render.engine = 'BLENDER_EEVEE' if v5 else 'BLENDER_EEVEE_NEXT'
    try:
        scn.eevee.taa_render_samples = 32
    except Exception:
        pass
scn.render.resolution_x = 960
scn.render.resolution_y = 540
scn.render.resolution_percentage = 100
scn.render.image_settings.file_format = 'PNG'
active = scn.camera
todo = [active] if active else []
for n in cams:
    ob = bpy.data.objects.get(n)
    if ob is not None and ob not in todo:
        todo.append(ob)
if not todo:
    print('no camera in file')
for i, cam in enumerate(todo):
    scn.camera = cam
    scn.render.filepath = os.path.join(folder, 'render.png' if i == 0 else 'render_%s.png' % cam.name)
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print('RENDERED', cam.name, scn.render.engine, '%.1fs' % (time.time() - t0), scn.render.filepath, 'frame', scn.frame_current)
