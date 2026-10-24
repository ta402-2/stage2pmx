# -*- coding: utf-8 -*-
"""
analyze.py
----------
シーンを読み取り専用で診断するモジュール。
ここに書く関数は .blend を一切変更しない（プロパティの代入やノードの追加もしない）。

「チェックだけする」ボタンと、「PMXに変換」の変換前診断の両方から呼ばれる共通コード。
"""

import bpy

# PMXに直接ジオメトリを持ち込める可能性があるオブジェクト種別
SHAPE_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT"}

# MMDとして実用上の目安（VPVP wikiなどで言われる経験則。コード内の注意喚起用の値）
VERTEX_WARN = 100_000
VERTEX_DANGER = 500_000


def is_hidden(obj):
    """「目」アイコン(hide_get)か「モニタ」アイコン(hide_viewport)のどちらかでビューポートから
    隠されているかどうか。viewlayer除外とは別軸。"""
    try:
        eye_hidden = obj.hide_get()
    except RuntimeError:
        # ビューレイヤーに存在しないオブジェクトは hide_get() が例外を投げることがある
        eye_hidden = True
    return bool(eye_hidden or obj.hide_viewport)


def is_excluded_from_view_layer(context, obj):
    """コレクション単位でビューレイヤーから除外されている場合、True。
    この場合は --include-hidden を付けても救えない（depsgraphに乗らない）。"""
    return obj.name not in context.view_layer.objects


def has_particle_instancing(obj):
    for psys in getattr(obj, "particle_systems", []):
        settings = psys.settings
        if settings is None:
            continue
        if getattr(settings, "render_type", "NONE") in {"OBJECT", "COLLECTION"}:
            return True
    return False


def has_geometry_nodes_instances(obj):
    """Geometry Nodes モディファイアのツリー内に、インスタンスを生成するノード
    (Instance on Points / Collection Info を Instance Geometry に使う 等) があるかを
    簡易的に判定する。確実ではないため「疑いがある」程度の扱い。"""
    for mod in obj.modifiers:
        if mod.type != "NODES" or mod.node_group is None:
            continue
        for node in _walk_node_tree(mod.node_group):
            if node.bl_idname in {
                "GeometryNodeInstanceOnPoints",
                "GeometryNodeInstancesToPoints",
                "GeometryNodeCollectionInfo",
            }:
                return True
    return False


def _walk_node_tree(node_tree, _seen=None):
    """ノードグループ入れ子もたどってノードを列挙する。"""
    if _seen is None:
        _seen = set()
    if node_tree.name in _seen:
        return
    _seen.add(node_tree.name)
    for node in node_tree.nodes:
        yield node
        if node.bl_idname == "GeometryNodeGroup" and node.node_tree is not None:
            yield from _walk_node_tree(node.node_tree, _seen)


def iter_candidate_objects(context):
    """シーン中のオブジェクトを走査し、PMXに関係しうるものを分類して返す。
    戻り値は dict のリスト（object 参照込み。JSON化する際は report.py 側で間引く）。
    """
    results = []
    for obj in context.scene.objects:
        excluded = is_excluded_from_view_layer(context, obj)
        entry = {
            "object": obj,
            "name": obj.name,
            "type": obj.type,
            "excluded_from_view_layer": excluded,
            "hidden": (not excluded) and is_hidden(obj),
            "is_shape": obj.type in SHAPE_TYPES,
            "is_collection_instance": obj.type == "EMPTY" and obj.instance_type == "COLLECTION",
            "is_particle_instancer": has_particle_instancing(obj),
            "is_gn_instancer": obj.type == "MESH" and has_geometry_nodes_instances(obj),
            "is_light_or_camera": obj.type in {"LIGHT", "CAMERA", "SPEAKER"},
            "is_armature": obj.type == "ARMATURE",
        }
        results.append(entry)
    return results


def classify_targets(context, include_hidden=False):
    """変換対象になりうるオブジェクトを整理する。
    戻り値:
        targets: 変換対象にする(または include_hidden 次第で対象にしうる)オブジェクト一覧
        excluded_hidden: 既定では除外される「隠した」オブジェクト一覧（情報用）
        excluded_viewlayer: ビューレイヤー除外で救えないオブジェクト一覧（情報用）
        info_only: ライト・カメラ・アーマチュア等、PMXに入らない旨を伝えるだけのオブジェクト
    """
    all_objs = iter_candidate_objects(context)

    targets = []
    excluded_hidden = []
    excluded_viewlayer = []
    info_only = []

    for e in all_objs:
        obj = e["object"]
        if e["is_armature"]:
            # 変換後に作るMMDアーマチュア自体は対象外(変換前シーンには通常存在しない)
            info_only.append(e)
            continue
        if e["is_light_or_camera"]:
            info_only.append(e)
            continue

        is_candidate = e["is_shape"] or e["is_collection_instance"] or e["is_particle_instancer"]
        if not is_candidate:
            continue

        if e["excluded_from_view_layer"]:
            excluded_viewlayer.append(e)
            continue

        if e["hidden"] and not include_hidden:
            excluded_hidden.append(e)
            continue

        targets.append(e)

    return {
        "targets": targets,
        "excluded_hidden": excluded_hidden,
        "excluded_viewlayer": excluded_viewlayer,
        "info_only": info_only,
    }


# ---------------------------------------------------------------------------
# マテリアル分類
# ---------------------------------------------------------------------------

# Base Color まで辿る際に「透過」とみなすノード(値を変えない中継ノード)
# 注意: Reroute(中継点)ノードの bl_idname は "NodeReroute" で、"REROUTE" は
# node.type 側の値。ここでは node.type と比較するのでこの値のままでよい。
PASSTHROUGH_NODE_TYPES = {"REROUTE"}
# UV変換を自力で解釈できるノード
UV_AWARE_NODE_TYPES = {"MAPPING", "UVMAP", "TEX_COORD"}


def _find_shader_output_surface_node(mat):
    """Material Output -> Surface に繋がるシェーダーノード(Principled/Emission等)を返す。"""
    if not mat.use_nodes or mat.node_tree is None:
        return None
    nt = mat.node_tree
    output = None
    for n in nt.nodes:
        if n.bl_idname == "ShaderNodeOutputMaterial" and n.is_active_output:
            output = n
            break
    if output is None:
        output = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
    if output is None or not output.inputs[0].is_linked:
        return None
    return output.inputs[0].links[0].from_node


def trace_base_color_chain(mat):
    """マテリアルのBase Color(相当)入力を上流にたどり、
    'SIMPLE_IMAGE' / 'FLAT' / 'COMPLEX' に分類する。

    戻り値: dict with keys:
        kind: 'SIMPLE_IMAGE' | 'FLAT' | 'COMPLEX' | 'NO_NODES'
        image: bpy.types.Image | None
        uv_node: ノード(UV Map) | None  (先頭以外のUVを指す場合)
        mapping_node: ノード(Mapping) | None
        flat_color: (r,g,b) | None
        chain: 通過したノード名のリスト(デバッグ/レポート用)
    """
    result = {
        "kind": "FLAT",
        "image": None,
        "uv_node": None,
        "mapping_node": None,
        "flat_color": (0.8, 0.8, 0.8),
        "chain": [],
    }

    if not mat.use_nodes or mat.node_tree is None:
        result["kind"] = "NO_NODES"
        result["flat_color"] = tuple(mat.diffuse_color[:3])
        return result

    surf = _find_shader_output_surface_node(mat)
    if surf is None:
        result["kind"] = "COMPLEX"
        return result

    base_input = surf.inputs.get("Base Color") or surf.inputs.get("Color")
    if base_input is None:
        # Mix Shader / Add Shader 等、"Base Color"/"Color" に相当する入力を
        # そもそも持たないシェーダーで終端している。単純な単色としては扱えない
        # ため COMPLEX にする(ベイク、またはベイク無効時は単色フォールバック)。
        result["kind"] = "COMPLEX"
        return result
    if not base_input.is_linked:
        # 何も繋がっていない -> ソケットのデフォルト値をFLATとして使う
        result["flat_color"] = tuple(base_input.default_value[:3])
        return result

    node = base_input.links[0].from_node
    chain = []
    while True:
        chain.append(node.name)
        if node.bl_idname == "ShaderNodeTexImage":
            # Image Texture ノードに辿り着いた。Base Color 側の経路はここまでに
            # Reroute だけを通っていれば SIMPLE_IMAGE。
            # Mapping / UV Map は Base Color の経路ではなく、この画像ノード自身の
            # "Vector" 入力側の別経路にぶら下がっているので、ここで改めてたどる。
            mapping_node, uv_node = _trace_vector_input(node)
            result["kind"] = "SIMPLE_IMAGE"
            result["image"] = node.image
            result["uv_node"] = uv_node
            result["mapping_node"] = mapping_node
            result["chain"] = chain
            return result
        if node.type in PASSTHROUGH_NODE_TYPES:
            if not node.inputs[0].is_linked:
                break
            node = node.inputs[0].links[0].from_node
            continue
        # それ以外のノード(Mix, ColorRamp, 頂点カラー, ノードグループ等)は複雑扱い
        result["kind"] = "COMPLEX"
        result["chain"] = chain
        return result

    # Image Texture に辿り着けなかった -> 複雑なケース
    result["kind"] = "COMPLEX"
    result["chain"] = chain
    return result


def _trace_vector_input(tex_image_node):
    """Image Texture ノードの "Vector" 入力を上流にたどり、
    Mapping ノードと(先頭以外を指す) UV Map ノードを検出する。
    Reroute は通過する。TexCoordで行き止まりなら先頭UV相当として扱う。
    戻り値: (mapping_node|None, uv_node|None)
    """
    vec_in = tex_image_node.inputs.get("Vector")
    if vec_in is None or not vec_in.is_linked:
        return None, None

    mapping_node = None
    uv_node = None
    node = vec_in.links[0].from_node
    seen = 0
    while seen < 16:
        seen += 1
        if node.type in PASSTHROUGH_NODE_TYPES:
            if not node.inputs[0].is_linked:
                break
            node = node.inputs[0].links[0].from_node
            continue
        if node.bl_idname == "ShaderNodeMapping":
            mapping_node = node
            in_vec = node.inputs.get("Vector")
            if in_vec is None or not in_vec.is_linked:
                break
            node = in_vec.links[0].from_node
            continue
        if node.bl_idname == "ShaderNodeUVMap":
            uv_node = node
            break
        if node.bl_idname == "ShaderNodeTexCoord":
            break  # UV出力(先頭UV相当)をそのまま使っている
        # それ以外の複雑なベクトル生成はサポート外(先頭UVのまま使う扱いにする)
        break
    return mapping_node, uv_node


def _resolve_reroute(node):
    """node が Reroute(中継点)なら、入力側を辿って実体のノードまで進める。"""
    seen = 0
    while node is not None and node.type == "REROUTE" and seen < 16:
        seen += 1
        if not node.inputs[0].is_linked:
            return None
        node = node.inputs[0].links[0].from_node
    return node


def _mix_shader_alpha(surf):
    """Mix Shader / Add Shader の出力で終端しているマテリアル(Alpha入力ソケットを
    持たない)について、Transparent BSDF を混ぜている場合のアルファを推定する。
    判定できなければ None を返す(呼び出し側はOPAQUE扱いのまま)。"""
    if surf is None or surf.bl_idname not in {"ShaderNodeMixShader", "ShaderNodeAddShader"}:
        return None

    shader_socket_indices = [i for i, s in enumerate(surf.inputs) if s.type == "SHADER"]
    transparent_pos = None  # shader_socket_indices内での位置(0 or 1)
    for pos, idx in enumerate(shader_socket_indices):
        sock = surf.inputs[idx]
        if not sock.is_linked:
            continue
        src = _resolve_reroute(sock.links[0].from_node)
        if src is not None and src.bl_idname == "ShaderNodeBsdfTransparent":
            transparent_pos = pos

    if transparent_pos is None:
        return None  # Transparentを混ぜていない(単なる複雑な不透明シェーダー)

    if surf.bl_idname == "ShaderNodeAddShader":
        # Add Shader は「足し算」で、Fac のような混合比が無いため、
        # Transparentを混ぜている時点で半透明とみなす(安全側の近似)。
        return {"mode": "VALUE", "value": 0.5, "image": None}

    fac = surf.inputs.get("Fac")
    if fac is None or not fac.is_linked:
        fac_val = float(fac.default_value) if fac is not None else 0.0
        # Mix Shader: inputs[1]がFac=0側、inputs[2]がFac=1側。
        # transparent_pos==0 なら inputs[1](Fac=0側)がTransparent。
        weight_transparent = (1.0 - fac_val) if transparent_pos == 0 else fac_val
        alpha_value = max(0.0, min(1.0, 1.0 - weight_transparent))
        return {"mode": "VALUE", "value": alpha_value, "image": None}

    fac_src = _resolve_reroute(fac.links[0].from_node)
    if fac_src is not None and fac_src.bl_idname == "ShaderNodeTexImage":
        return {"mode": "IMAGE_ALPHA", "value": 1.0, "image": fac_src.image}
    # Fac が複雑な式につながっている -> 値までは追えないが透過はある、として半透明扱い
    return {"mode": "VALUE", "value": 0.5, "image": None}


def analyze_alpha(mat):
    """Principled BSDFのAlpha入力を調べ、透過の種類を判定する。
    戻り値: dict(mode='OPAQUE'|'VALUE'|'IMAGE_ALPHA', value=float, image=Image|None)
    """
    out = {"mode": "OPAQUE", "value": 1.0, "image": None}
    if not mat.use_nodes or mat.node_tree is None:
        # MMD Tools が実際に参照するのも Material.diffuse_color[3] であり、
        # 2.8 以降の Material に 'alpha' 属性は存在しない(常に1.0になってしまう)。
        out["value"] = float(mat.diffuse_color[3])
        if out["value"] < 0.999:
            out["mode"] = "VALUE"
        return out

    surf = _find_shader_output_surface_node(mat)
    if surf is None or "Alpha" not in surf.inputs:
        # Mix Shader / Add Shader 等、Alpha入力ソケットを持たないシェーダーで
        # 終端している場合でも、Transparent BSDF を混ぜていれば透過として扱う。
        mixed = _mix_shader_alpha(surf)
        if mixed is not None:
            return mixed
        return out

    alpha_in = surf.inputs["Alpha"]
    if not alpha_in.is_linked:
        out["value"] = float(alpha_in.default_value)
        if out["value"] < 0.999:
            out["mode"] = "VALUE"
        return out

    # 繋がっている場合、その先が画像のAlpha出力かどうかをたどる
    node = alpha_in.links[0].from_node
    seen = 0
    while seen < 8:
        seen += 1
        if node.bl_idname == "ShaderNodeTexImage":
            out["mode"] = "IMAGE_ALPHA"
            out["image"] = node.image
            return out
        if node.type == "REROUTE" and node.inputs[0].is_linked:
            node = node.inputs[0].links[0].from_node
            continue
        break
    out["mode"] = "IMAGE_ALPHA"  # 画像まで辿れなくても「何か複雑な透過」として画像相当扱い
    return out


def classify_material(mat):
    """マテリアル1つ分の分類結果をまとめて返す。"""
    base = trace_base_color_chain(mat)
    alpha = analyze_alpha(mat)
    warnings = []
    if base["kind"] == "SIMPLE_IMAGE" and base["image"] is None:
        warnings.append("Image Textureノードに画像が設定されていません")
    return {
        "material": mat,
        "name": mat.name,
        "base": base,
        "alpha": alpha,
        "use_backface_culling": getattr(mat, "use_backface_culling", False),
        "warnings": warnings,
    }


def diagnose_scene(context, include_hidden=False):
    """変換を一切せず、現状のシーンを診断してレポート用データを作る。"""
    classification = classify_targets(context, include_hidden=include_hidden)

    materials_seen = {}
    for e in classification["targets"]:
        obj = e["object"]
        if obj.type != "MESH" or obj.data is None:
            continue
        for mat in obj.data.materials:
            if mat is None or mat.name in materials_seen:
                continue
            materials_seen[mat.name] = classify_material(mat)

    vertex_estimate = 0
    for e in classification["targets"]:
        obj = e["object"]
        if obj.type == "MESH" and obj.data is not None:
            vertex_estimate += len(obj.data.vertices)

    return {
        "classification": classification,
        "materials": materials_seen,
        "vertex_estimate": vertex_estimate,
    }
