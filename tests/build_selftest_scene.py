# -*- coding: utf-8 -*-
"""
自己テスト用の簡単なステージシーンを作って保存する。
blender -b --factory-startup -P build_selftest_scene.py -- <保存先.blend>
"""
import os
import sys

import bpy

argv = sys.argv
argv = argv[argv.index("--") + 1:] if "--" in argv else []
OUT_BLEND = argv[0]
WORK_DIR = os.path.dirname(OUT_BLEND)
os.makedirs(WORK_DIR, exist_ok=True)
TEX_DIR = os.path.join(WORK_DIR, "src_textures")
os.makedirs(TEX_DIR, exist_ok=True)

# 既定のCube等をすべて削除してまっさらにする
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)

# --- 画像を1枚、外部PNGとして用意(相対パスで参照させる) ---
img = bpy.data.images.new("checker", 8, 8)
import random
random.seed(1)
px = []
for i in range(8 * 8):
    v = 1.0 if (i // 8 + i % 8) % 2 == 0 else 0.2
    px.extend([v, v, v, 1.0])
img.pixels = px
img_path = os.path.join(TEX_DIR, "checker.png")
img.filepath_raw = img_path
img.file_format = "PNG"
img.save()
# 相対パスで参照し直す(blendファイル保存後に//が効く)
img.filepath = bpy.path.relpath(img_path, start=WORK_DIR)


def new_object_with_mesh(name, mesh_add_op, location):
    mesh_add_op(location=location)
    obj = bpy.context.active_object
    obj.name = name
    return obj


# A: SIMPLE_IMAGE マテリアル(Image Texture -> Base Color 直結)
a = new_object_with_mesh("A_simple_image", bpy.ops.mesh.primitive_plane_add, (0, 0, 0))
mat_a = bpy.data.materials.new("M_simple_image")
if hasattr(mat_a, "use_nodes"): mat_a.use_nodes = True   # 6.0 で属性ごと削除予定
nt = mat_a.node_tree
bsdf = nt.nodes["Principled BSDF"]
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = img
nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
a.data.materials.append(mat_a)

# B: FLAT マテリアル(Base Colorに何も繋がず既定値の色を使う)
b = new_object_with_mesh("B_flat", bpy.ops.mesh.primitive_plane_add, (3, 0, 0))
mat_b = bpy.data.materials.new("M_flat")
if hasattr(mat_b, "use_nodes"): mat_b.use_nodes = True   # 6.0 で属性ごと削除予定
mat_b.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.9, 0.2, 0.2, 1.0)
b.data.materials.append(mat_b)

# C: COMPLEX マテリアル(ノイズ+カラーランプ -> ベイクが必要)
c = new_object_with_mesh("C_complex", bpy.ops.mesh.primitive_uv_sphere_add, (6, 0, 0))
mat_c = bpy.data.materials.new("M_complex")
if hasattr(mat_c, "use_nodes"): mat_c.use_nodes = True   # 6.0 で属性ごと削除予定
nt_c = mat_c.node_tree
bsdf_c = nt_c.nodes["Principled BSDF"]
noise = nt_c.nodes.new("ShaderNodeTexNoise")
ramp = nt_c.nodes.new("ShaderNodeValToRGB")
nt_c.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
nt_c.links.new(ramp.outputs["Color"], bsdf_c.inputs["Base Color"])
c.data.materials.append(mat_c)

# D: Mapping ノード経由の SIMPLE_IMAGE (スケール2倍・Z回転あり)
d = new_object_with_mesh("D_mapped_image", bpy.ops.mesh.primitive_plane_add, (0, 3, 0))
mat_d = bpy.data.materials.new("M_mapped_image")
if hasattr(mat_d, "use_nodes"): mat_d.use_nodes = True   # 6.0 で属性ごと削除予定
nt_d = mat_d.node_tree
bsdf_d = nt_d.nodes["Principled BSDF"]
texcoord = nt_d.nodes.new("ShaderNodeTexCoord")
mapping = nt_d.nodes.new("ShaderNodeMapping")
mapping.inputs["Location"].default_value = (0.1, 0.0, 0.0)
mapping.inputs["Rotation"].default_value = (0.0, 0.0, 0.3)
mapping.inputs["Scale"].default_value = (2.0, 2.0, 1.0)
tex_d = nt_d.nodes.new("ShaderNodeTexImage")
tex_d.image = img
nt_d.links.new(texcoord.outputs["UV"], mapping.inputs["Vector"])
nt_d.links.new(mapping.outputs["Vector"], tex_d.inputs["Vector"])
nt_d.links.new(tex_d.outputs["Color"], bsdf_d.inputs["Base Color"])
d.data.materials.append(mat_d)

# E: 半透明(Alpha=0.4)
e = new_object_with_mesh("E_translucent", bpy.ops.mesh.primitive_plane_add, (3, 3, 0))
mat_e = bpy.data.materials.new("M_translucent")
if hasattr(mat_e, "use_nodes"): mat_e.use_nodes = True   # 6.0 で属性ごと削除予定
bsdf_e = mat_e.node_tree.nodes["Principled BSDF"]
bsdf_e.inputs["Base Color"].default_value = (0.2, 0.4, 0.9, 1.0)
bsdf_e.inputs["Alpha"].default_value = 0.4
mat_e.blend_method = "BLEND" if hasattr(mat_e, "blend_method") else mat_e.blend_method
e.data.materials.append(mat_e)

# F: カーブ(メッシュ化が必要)
curve_data = bpy.data.curves.new("StageEdgeCurve", type="CURVE")
curve_data.dimensions = "3D"
curve_data.bevel_depth = 0.05
spline = curve_data.splines.new("POLY")
spline.points.add(2)
spline.points[0].co = (6, 3, 0, 1)
spline.points[1].co = (7, 4, 0, 1)
spline.points[2].co = (8, 3, 0, 1)
f = bpy.data.objects.new("F_curve", curve_data)
bpy.context.scene.collection.objects.link(f)
mat_f = bpy.data.materials.new("M_curve")
if hasattr(mat_f, "use_nodes"): mat_f.use_nodes = True   # 6.0 で属性ごと削除予定
mat_f.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.3, 0.9, 0.3, 1.0)
f.data.materials.append(mat_f)

# G: 非表示(モニタアイコン)のオブジェクト -> 既定では除外されるはず
g = new_object_with_mesh("G_hidden", bpy.ops.mesh.primitive_cube_add, (0, 6, 0))
mat_g = bpy.data.materials.new("M_hidden")
if hasattr(mat_g, "use_nodes"): mat_g.use_nodes = True   # 6.0 で属性ごと削除予定
mat_g.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.5, 0.5, 0.9, 1.0)
g.data.materials.append(mat_g)
g.hide_viewport = True

# H: 負のスケール(X方向ミラー)を持つオブジェクト -> スケール適用で面の向きを正す対象
h = new_object_with_mesh("H_negative_scale", bpy.ops.mesh.primitive_cube_add, (-3, 6, 0))
h.scale.x = -1.0
mat_h = bpy.data.materials.new("M_negative_scale")
if hasattr(mat_h, "use_nodes"): mat_h.use_nodes = True   # 6.0 で属性ごと削除予定
mat_h.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.9, 0.9, 0.2, 1.0)
h.data.materials.append(mat_h)

# I: 画像ファイルが見つからないケース -> 単色フォールバックのテスト
i = new_object_with_mesh("I_missing_image", bpy.ops.mesh.primitive_plane_add, (3, 6, 0))
missing_img = bpy.data.images.new("missing_tex", 4, 4)
missing_img.filepath = "//does_not_exist/missing.png"
missing_img.source = "FILE"
mat_i = bpy.data.materials.new("M_missing_image")
if hasattr(mat_i, "use_nodes"): mat_i.use_nodes = True   # 6.0 で属性ごと削除予定
nt_i = mat_i.node_tree
tex_i = nt_i.nodes.new("ShaderNodeTexImage")
tex_i.image = missing_img
nt_i.links.new(tex_i.outputs["Color"], nt_i.nodes["Principled BSDF"].inputs["Base Color"])
i.data.materials.append(mat_i)

# ライトとカメラ(PMXに入らない旨の情報表示テスト用)
light_data = bpy.data.lights.new("SunLight", type="SUN")
light_obj = bpy.data.objects.new("H_light", light_data)
bpy.context.scene.collection.objects.link(light_obj)

bpy.context.view_layer.update()

bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
print(f"[build_selftest_scene] saved: {OUT_BLEND}")
