# -*- coding: utf-8 -*-
"""
make_bake_detail_stage.py  --  「大きいオブジェクトほどベイク画像を自動で大きくする」機能のテスト用シーン
    blender -b --factory-startup -P tests/make_bake_detail_stage.py -- <出力先ディレクトリ>
同じ『計算で作った模様』(ノイズ)の材質を、大きさの違う3つのオブジェクトに付ける:
    BigFloor  40m × 40m の床      → 既定(1px ≈ 1cm)なら 4096px
    LongWall  20m × 0.2m × 3m の壁 → 2048px
    SmallBox  1m の箱              → 1024px(設定値のまま)
出力: <出力先>/bake_detail.blend
"""
import os
import sys
import bpy


def _out_dir():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    if not rest:
        raise SystemExit("出力先ディレクトリを指定してください: -- <出力先ディレクトリ>")
    return os.path.abspath(rest[0])


def _noise_material(name):
    mat = bpy.data.materials.new(name)
    if hasattr(mat, "use_nodes"): mat.use_nodes = True   # 6.0 で属性ごと削除予定
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None) or nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.55, 0.30, 0.12, 1.0)
    ramp.color_ramp.elements[1].color = (0.95, 0.85, 0.60, 1.0)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def _add(name, kind, location, scale, mat):
    if kind == "plane":
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=location)
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    ob = bpy.context.active_object
    ob.name = name
    ob.data.name = name + "_mesh"
    ob.scale = scale
    ob.data.materials.append(mat)
    return ob


def main():
    out = _out_dir()
    os.makedirs(out, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mat = _noise_material("ProcNoise")
    _add("BigFloor", "plane", (0.0, 0.0, 0.0), (40.0, 40.0, 1.0), mat)
    _add("LongWall", "cube", (0.0, 22.0, 1.5), (20.0, 0.2, 3.0), mat)
    _add("SmallBox", "cube", (5.0, -5.0, 0.5), (1.0, 1.0, 1.0), mat)
    path = os.path.join(out, "bake_detail.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path, compress=False)
    print("[make_bake_detail_stage] saved:", path)


main()
