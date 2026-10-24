# -*- coding: utf-8 -*-
"""
materials.py
------------
マテリアルをMMD用に仕立てる処理。
- ベース画像の特定（analyze.classify_material の結果を使う）
- Mapping ノードのUVへの焼き込み
- 複雑なマテリアルのベイク（Cyclesで拡散色のみ）
- 画像をPNGとして書き出す
- mmd_material の値を直接設定する
"""

import math
import os

import bpy
from mathutils import Euler, Vector

from . import analyze

# ステージ用の既定値。MMD Tools の mmd_material プロパティ定義(properties/material.py)の
# デフォルト値や PMX の意味(どの項目が見た目にどう影響するか)を踏まえつつ、
# 「ステージはキャラクターと違って派手な光沢やエッジが不要」という観点で控えめに決めている。
DEFAULT_SPECULAR = (0.2, 0.2, 0.2)  # 強い光沢はステージに不要なため控えめ
DEFAULT_SHININESS = 5.0  # 低めにして広く弱いハイライトにする(MMD Toolsの素の既定値50は人物向け)
DEFAULT_ENABLE_EDGE = False  # ステージに輪郭線(トゥーンエッジ)は通常不要


_KNOWN_IMAGE_EXTS = (
    ".png", ".bmp", ".jpg", ".jpeg", ".tga", ".tif", ".tiff",
    ".exr", ".hdr", ".webp",
)


def safe_filename(name):
    # bpy.data.images.load() で読み込んだ画像は、名前が "foo.png" のように
    # 拡張子付きになっていることがある。ここで一旦その拡張子を取り除いてから
    # 使わないと、後で ".png" を足したときに "foo_png.png" のような
    # 二重拡張子の壊れた名前になってしまう。
    base, ext = os.path.splitext(name)
    if ext.lower() in _KNOWN_IMAGE_EXTS:
        name = base
    keep = "".join(c if (c.isalnum() or c in "-_") else "_" for c in name)
    return keep[:80] or "image"


def need_png_reexport(image):
    """パック画像・EXR/HDR/WebP等、そのままではMMD Toolsのコピー処理で
    安全に扱えない画像かどうかを判定する。"""
    if image is None:
        return False
    if image.packed_file is not None:
        return True
    fmt = (image.file_format or "").upper()
    if fmt in {"PNG", "BMP", "JPEG", "TARGA", "TARGA_RAW"}:
        # 既存ファイルが実在する通常形式ならそのまま使える
        try:
            path = bpy.path.abspath(image.filepath_raw or image.filepath)
        except Exception:
            path = ""
        return not (path and os.path.isfile(path))
    return True  # EXR/HDR/WEBP/OPEN_EXR等はPNG化する


def export_image_as_png(image, out_dir, warnings):
    """画像をPNGとして out_dir に書き出し、絶対パスを返す。失敗したら None。"""
    os.makedirs(out_dir, exist_ok=True)
    fname = safe_filename(image.name)
    if not fname.lower().endswith(".png"):
        fname += ".png"
    dest = os.path.join(out_dir, fname)
    # 重複回避
    base, ext = os.path.splitext(dest)
    i = 1
    while os.path.exists(dest):
        dest = f"{base}_{i}{ext}"
        i += 1
    try:
        # 元画像を壊さないようコピーしてから形式変換する
        tmp = image.copy()
        tmp.file_format = "PNG"
        tmp.filepath_raw = dest
        tmp.save()
        bpy.data.images.remove(tmp)
        return dest
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"画像 '{image.name}' のPNG書き出しに失敗しました: {exc}")
        return None


def resolve_image_path(image, out_dir, warnings):
    """mmd_base_tex に使う画像の「実ファイルパス」を決める。
    必要ならPNGとして out_dir に書き出す。画像がNoneなら None を返す。"""
    if image is None:
        return None
    if not need_png_reexport(image):
        path = bpy.path.abspath(image.filepath_raw or image.filepath)
        if path and os.path.isfile(path):
            return path
    return export_image_as_png(image, out_dir, warnings)


def _load_or_get_image_for_path(path):
    for img in bpy.data.images:
        try:
            if img.filepath and os.path.normcase(os.path.abspath(bpy.path.abspath(img.filepath))) == os.path.normcase(path):
                return img
        except Exception:  # noqa: BLE001
            continue
    return bpy.data.images.load(path)


def get_or_create_mmd_base_tex_node(mat):
    nt = mat.node_tree
    node = nt.nodes.get("mmd_base_tex")
    if node is None:
        node = nt.nodes.new("ShaderNodeTexImage")
        node.name = "mmd_base_tex"
        node.location = (-400, 300)
    return node


def apply_mapping_to_uv(obj, mat_index, mapping_node, warnings):
    """Mapping ノード(POINT/TEXTURE, 位置・Z回転・スケール)の変換を、
    対象材質が使われている面のUV0に焼き込む。"""
    me = obj.data
    if not me.uv_layers:
        return
    uv_layer = me.uv_layers[0]

    loc = mapping_node.inputs.get("Location")
    rot = mapping_node.inputs.get("Rotation")
    sca = mapping_node.inputs.get("Scale")
    loc = Vector(loc.default_value) if loc is not None else Vector((0, 0, 0))
    rot = Euler(rot.default_value) if rot is not None else Euler((0, 0, 0))
    sca = Vector(sca.default_value) if sca is not None else Vector((1, 1, 1))
    map_type = getattr(mapping_node, "vector_type", "POINT")

    cos_a = math.cos(rot.z)
    sin_a = math.sin(rot.z)

    def rotate_z(x, y, inverse=False):
        a = -rot.z if inverse else rot.z
        c, s = math.cos(a), math.sin(a)
        return x * c - y * s, x * s + y * c

    def transform(u, v):
        if map_type == "TEXTURE":
            x, y = u - loc.x, v - loc.y
            x, y = rotate_z(x, y, inverse=True)
            sx = sca.x if abs(sca.x) > 1e-8 else 1e-8
            sy = sca.y if abs(sca.y) > 1e-8 else 1e-8
            return x / sx, y / sy
        # POINT および既定のケース
        x, y = u * sca.x, v * sca.y
        x, y = rotate_z(x, y, inverse=False)
        return x + loc.x, y + loc.y

    changed = False
    for poly in me.polygons:
        if poly.material_index != mat_index:
            continue
        for li in poly.loop_indices:
            uv = uv_layer.data[li].uv
            nu, nv = transform(uv.x, uv.y)
            uv_layer.data[li].uv = (nu, nv)
            changed = True
    if not changed:
        warnings.append(f"'{mat_index}'番材質: Mapping焼き込み対象の面が見つかりませんでした")


def promote_uv_to_first(obj, uv_name, warnings):
    """uv_name のUVレイヤーのデータを先頭(UV0)にコピーする。
    (MMD Toolsのエクスポータは常に先頭UVレイヤーだけを見るため)"""
    me = obj.data
    src = me.uv_layers.get(uv_name)
    if src is None or me.uv_layers[0].name == uv_name:
        return
    dst = me.uv_layers[0]
    for i in range(len(dst.data)):
        dst.data[i].uv = src.data[i].uv
    warnings.append(
        f"オブジェクト『{obj.name}』: 2枚目以降にあったUV(模様の貼り付け位置情報)『{uv_name}』を、"
        "PMXに使われる1枚目の位置へコピーしました。模様がずれていないか確認してください"
    )


def bake_diffuse_color(context, obj, mat, size, out_dir, warnings):
    """Cyclesで「拡散色(COLOR)のみ」を先頭UVへベイクし、PNGとして保存する。
    照明・反射・影は含まれない(ライティング無しの色だけ)。"""
    me = obj.data
    if not me.uv_layers:
        prev_active = context.view_layer.objects.active
        for o in context.selected_objects:
            o.select_set(False)
        obj.select_set(True)
        context.view_layer.objects.active = obj
        try:
            # bpy.ops.uv.smart_project は「編集モードで、対象の面が選択されている」
            # ことを要求する(poll)。オブジェクトモードのまま呼ぶと
            # RuntimeError(poll failed)で変換全体が落ちてしまうため、
            # 編集モードに入って全選択してから呼び、必ずオブジェクトモードへ戻す。
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project()
            warnings.append(f"オブジェクト'{obj.name}': UVが無かったのでSmart UV Projectで作成しました")
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
            context.view_layer.objects.active = prev_active

    os.makedirs(out_dir, exist_ok=True)
    img_name = safe_filename(f"{obj.name}_{mat.name}_baked")
    image = bpy.data.images.new(img_name, size, size, alpha=True)

    node = get_or_create_mmd_base_tex_node(mat)
    node.image = image
    nt = mat.node_tree
    for n in nt.nodes:
        n.select = False
    node.select = True
    nt.nodes.active = node

    scene = context.scene
    prev_engine = scene.render.engine
    prev_selected = list(context.selected_objects)
    prev_active = context.view_layer.objects.active
    for o in prev_selected:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj

    try:
        scene.render.engine = "CYCLES"
        bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, margin=4)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"マテリアル'{mat.name}'のベイクに失敗しました: {exc}")
        bpy.data.images.remove(image)
        return None, None
    finally:
        scene.render.engine = prev_engine
        for o in context.selected_objects:
            o.select_set(False)
        for o in prev_selected:
            o.select_set(True)
        context.view_layer.objects.active = prev_active

    dest = os.path.join(out_dir, img_name + ".png")
    image.file_format = "PNG"
    image.filepath_raw = dest
    image.save()
    return image, dest


def average_color_fallback(mat):
    """--no-bake のときのフォールバック。マテリアルの代表色を単色で近似する。"""
    if mat.use_nodes and mat.node_tree is not None:
        surf = analyze._find_shader_output_surface_node(mat)
        if surf is not None:
            base_in = surf.inputs.get("Base Color") or surf.inputs.get("Color")
            if base_in is not None:
                return tuple(base_in.default_value[:3])
    return tuple(mat.diffuse_color[:3])


def setup_mmd_material(mat, image_path, flat_color, alpha_info, warnings):
    """mmd_material の値を直接設定し、必要なら mmd_base_tex ノードを用意する。"""
    mmd = mat.mmd_material

    diffuse = tuple(flat_color[:3])
    mmd.diffuse_color = diffuse
    # ambient = diffuseの半分 … MMD Tools の convert_to_mmd_material 内の慣例
    # (core/material.py: "ambient should be half the diffuse") に合わせた
    mmd.ambient_color = tuple(min(1.0, c * 0.5) for c in diffuse)
    mmd.specular_color = DEFAULT_SPECULAR
    mmd.shininess = DEFAULT_SHININESS
    mmd.is_double_sided = not getattr(mat, "use_backface_culling", False)
    mmd.enabled_toon_edge = DEFAULT_ENABLE_EDGE
    mmd.enabled_drop_shadow = True
    mmd.enabled_self_shadow = True

    if alpha_info["mode"] == "VALUE":
        mmd.alpha = alpha_info["value"]
        # 半透明は自身の影が濃く落ちると不自然なことが多いので自己シャドウマップは切る
        mmd.enabled_self_shadow_map = alpha_info["value"] > 0.999
    else:
        mmd.alpha = 1.0
        mmd.enabled_self_shadow_map = True

    # MMD Tools のエクスポータはテクスチャ相対パス欄が絶対パス扱いだとコピーしない
    # (exporter.py の sync_filename/copy_textures 挙動) ため、必ず空にしておき
    # 自動生成に任せる。
    mmd.texture_rel_path = ""

    if image_path:
        img = _load_or_get_image_for_path(image_path)
        node = get_or_create_mmd_base_tex_node(mat)
        node.image = img
        return img
    else:
        # 画像を使わないなら mmd_base_tex ノードは置かない(残っていれば消す)
        nt = mat.node_tree
        existing = nt.nodes.get("mmd_base_tex") if (mat.use_nodes and nt) else None
        if existing is not None:
            nt.nodes.remove(existing)
        return None
