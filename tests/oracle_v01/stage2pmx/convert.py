# -*- coding: utf-8 -*-
"""
convert.py
----------
変換パイプライン本体。check-onlyの診断(analyze.py)を土台に、
実際にシーンを(破壊的に)加工してMMD Toolsでエクスポートできる状態に仕立て、
PMXを書き出し、読み戻し検証までを行う。

このモジュールは「作業用に複製された.blend」の上で動くことを前提にしている
(呼び出し側 = __init__.py / cli.py が複製を用意する)。
"""

import os
import time

import bpy

from . import analyze
from . import materials as matmod
from . import mmd_bridge


def _deselect_all(context):
    for o in context.selected_objects:
        o.select_set(False)


def _set_active(context, obj):
    context.view_layer.objects.active = obj


def _truncate_utf8_safe(name, max_bytes):
    """オブジェクト名・ボーン名はBlender内部ではUTF-8のバイト数で上限管理されている
    (文字数ではない)。[:N]のような文字数での切り詰めは、日本語名ではNバイトより
    かなり手前で頭打ちになる一方、マルチバイト文字の途中でバイト列を切ると
    UnicodeDecodeErrorになる。ここではバイト数で切り、文字の境界をまたいで
    切れてしまった末尾のバイトだけを捨てる。"""
    raw = name.encode("utf-8")
    if len(raw) <= max_bytes:
        return name
    raw = raw[:max_bytes]
    while raw:
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raw = raw[:-1]
    return ""


# ---------------------------------------------------------------------------
# Step 1: 実体化
# ---------------------------------------------------------------------------

def _inject_realize_instances(obj, warnings):
    touched = False
    for mod in obj.modifiers:
        if mod.type != "NODES" or mod.node_group is None:
            continue
        ng = mod.node_group
        if ng.users > 1:
            ng = ng.copy()
            mod.node_group = ng
        out_node = next((n for n in ng.nodes if n.bl_idname == "NodeGroupOutput"), None)
        if out_node is None:
            continue
        for sock_in in out_node.inputs:
            if sock_in.type != "GEOMETRY" or not sock_in.is_linked:
                continue
            link = sock_in.links[0]
            if link.from_node.bl_idname == "GeometryNodeRealizeInstances":
                continue
            from_socket = link.from_socket
            ri = ng.nodes.new("GeometryNodeRealizeInstances")
            ri.location = (out_node.location.x - 200, out_node.location.y)
            ng.links.new(from_socket, ri.inputs[0])
            ng.links.new(ri.outputs[0], sock_in)
            touched = True
    if touched:
        warnings.append(
            f"『{obj.name}』: 複製する仕組み(ジオメトリノード)を、実際の形として固定する処理を"
            "自動で行いました。見た目が元と変わっていないか、一度ビューポートで確認してください"
            "(通常は問題ありません)"
        )
    return touched


def realize_objects(context, target_entries, ancestor_map, actions, warnings):
    """実体化フェーズ。target_entries は analyze.classify_targets() の 'targets' 配列。"""

    # Phase A: パーティクル / コレクションインスタンスの実体化
    # 実体化元ごとに1つずつ bpy.ops.object.duplicates_make_real を呼ぶ(複数を
    # まとめて選択して1回で呼ぶと、新しくできたオブジェクトが全部「選択していた
    # 先頭の実体化元」の子孫として記録されてしまい、--part-bones 使用時に
    # 2つ目以降の実体化元のボーンが作られなくなるため)。
    instancer_objs = [e["object"] for e in target_entries if e["is_particle_instancer"] or e["is_collection_instance"]]
    if instancer_objs:
        total_new = 0
        for inst_obj in instancer_objs:
            if inst_obj.name not in context.scene.objects:
                continue
            before_names = {o.name for o in context.scene.objects}
            _deselect_all(context)
            inst_obj.select_set(True)
            _set_active(context, inst_obj)
            try:
                bpy.ops.object.duplicates_make_real(use_base_parent=True, use_hierarchy=True)
                after_names = {o.name for o in context.scene.objects}
                new_names = after_names - before_names
                src_root = ancestor_map.get(inst_obj.name, inst_obj.name)
                for n in new_names:
                    # 実体化元の祖先名を引き継ぐ(見つからなければ実体化元自身)
                    ancestor_map[n] = src_root
                total_new += len(new_names)
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"'{inst_obj.name}'の実体化に失敗しました: {exc}")
        actions.append(
            f"パーティクル/コレクションインスタンス {len(instancer_objs)}個を実体化し、"
            f"{total_new}個のメッシュを生成しました"
        )

    # Phase B: GNインスタンス実体化 + カーブ/サーフェス/テキスト/メタボールのメッシュ化
    for e in target_entries:
        obj = e["object"]
        if obj.name not in context.scene.objects:
            continue
        orig_type = e["type"]
        needs_convert = obj.type in {"CURVE", "SURFACE", "FONT", "META"}
        if e["is_gn_instancer"]:
            _inject_realize_instances(obj, warnings)
            needs_convert = True
        if needs_convert and obj.type != "MESH":
            _deselect_all(context)
            obj.select_set(True)
            _set_active(context, obj)
            try:
                bpy.ops.object.convert(target="MESH")
                actions.append(f"'{obj.name}'をメッシュに変換しました({orig_type}→MESH)")
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"'{obj.name}'のメッシュ変換に失敗しました: {exc}")
        elif needs_convert:
            # GN実体化のみでtype=='MESH'の場合も、evaluatedの結果を確実に焼き込むため convert する
            _deselect_all(context)
            obj.select_set(True)
            _set_active(context, obj)
            try:
                bpy.ops.object.convert(target="MESH")
                actions.append(f"'{obj.name}': Geometry Nodesのインスタンスを実メッシュへ焼き込みました")
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"'{obj.name}'の実体化に失敗しました: {exc}")

    # Phase C: ライブラリリンクのローカル化、メッシュデータのシングルユーザー化
    try:
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.make_local(type="ALL")
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"ライブラリリンクのローカル化でエラー: {exc}")
    try:
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.make_single_user(type="SELECTED_OBJECTS", object=True, obdata=True, material=False, animation=False)
        actions.append("リンク/共有データをローカル化・シングルユーザー化しました")
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"シングルユーザー化でエラー: {exc}")

    # Phase D: 負のスケールを適用して面の向きを正す
    fixed = 0
    for obj in list(context.scene.objects):
        if obj.type != "MESH":
            continue
        try:
            if obj.matrix_world.determinant() < 0:
                _deselect_all(context)
                obj.select_set(True)
                _set_active(context, obj)
                bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
                fixed += 1
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"'{obj.name}'の負スケール補正に失敗しました: {exc}")
    if fixed:
        actions.append(f"負のスケールを持つオブジェクト{fixed}個のスケールを適用し、面の向きを補正しました")


def collect_mesh_objects(context, target_entries, ancestor_map):
    """実体化後、実際にPMXに入りうる MESH オブジェクトの一覧を作る。"""
    target_names = set()
    for e in target_entries:
        name = e["object"].name if e["object"].name in bpy.data.objects else None
        if name:
            target_names.add(name)
    # 実体化で増えた/変わったオブジェクトも ancestor_map のキーに含まれているので合算
    target_names |= set(ancestor_map.keys())

    result = []
    for name in target_names:
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "MESH" or obj.data is None:
            continue
        if len(obj.data.vertices) == 0:
            continue
        result.append(obj)
    return result


# ---------------------------------------------------------------------------
# Step 2: マテリアル
# ---------------------------------------------------------------------------

DRAW_CLASS_OPAQUE = 0
DRAW_CLASS_IMAGE_ALPHA = 1
DRAW_CLASS_TRANSLUCENT = 2


def _draw_class_of(alpha_info):
    if alpha_info["mode"] == "IMAGE_ALPHA":
        return DRAW_CLASS_IMAGE_ALPHA
    if alpha_info["mode"] == "VALUE" and alpha_info["value"] < 0.999:
        return DRAW_CLASS_TRANSLUCENT
    return DRAW_CLASS_OPAQUE


def process_materials(context, mesh_objects, options, out_dir, actions, warnings, unfixable):
    """各マテリアルを分類し、mmd_material を設定する。戻り値: {mat_name: draw_class}

    マテリアルの種類判定・mmd_material設定(画像/単色/透過)は材質ごとに1回だけ行うが、
    UVへの焼き込み(先頭UV昇格・Mappingノードの変換)はオブジェクトごとのメッシュデータに
    対する操作なので、同じ材質を複数オブジェクトが共有していても毎回全オブジェクトに対して行う。
    """
    bake_dir = os.path.join(out_dir, "_baked_textures")
    draw_class_by_mat = {}
    mat_setup = {}  # mat_name -> {"kind", "uv_node", "mapping_node"} (初回判定結果のキャッシュ)

    # 複数オブジェクトで共有されているCOMPLEXマテリアルは、ベイクのために
    # オブジェクトごとへ複製しておく(1画像が複数オブジェクトの見た目を代表しないように)。
    mat_usage = {}
    for obj in mesh_objects:
        for slot in obj.material_slots:
            if slot.material is None:
                continue
            mat_usage.setdefault(slot.material.name, []).append(obj)

    for mat_name, users in mat_usage.items():
        mat = bpy.data.materials.get(mat_name)
        if mat is None or len(set(u.name for u in users)) <= 1:
            continue
        cls = analyze.trace_base_color_chain(mat)
        if cls["kind"] != "COMPLEX":
            continue
        # 2つめ以降のオブジェクトには複製を割り当てる
        for obj in users[1:]:
            new_mat = mat.copy()
            for slot in obj.material_slots:
                if slot.material is not None and slot.material.name == mat_name:
                    slot.material = new_mat
        actions.append(f"マテリアル'{mat_name}'は複数オブジェクトで共有されていたため、ベイク用にオブジェクトごとへ複製しました")

    for obj in mesh_objects:
        for slot_index, slot in enumerate(obj.material_slots):
            mat = slot.material
            if mat is None:
                continue
            mat_warnings = []

            try:
                if mat.name not in mat_setup:
                    base = analyze.trace_base_color_chain(mat)
                    alpha_info = analyze.analyze_alpha(mat)

                    image_path = None
                    flat_color = (0.8, 0.8, 0.8)

                    if base["kind"] == "SIMPLE_IMAGE":
                        image = base["image"]
                        if image is None:
                            unfixable.append(
                                f"マテリアル『{mat.name}』には画像が割り当てられていません。"
                                "いまは代わりに単色(灰色)で書き出しています。\n"
                                "  直すには: ①対象オブジェクトをクリックして選ぶ → "
                                "②右側のプロパティ一覧の『マテリアル』タブ(赤い玉のアイコン)を開く → "
                                "③画面上部を『Shading』タブに切り替え、ノード編集画面で"
                                "『Image Texture』という箱を見つけて、その画像欄で正しい画像を設定してください。"
                            )
                            flat_color = (0.8, 0.8, 0.8)
                        else:
                            abspath = bpy.path.abspath(image.filepath_raw or image.filepath) if image.filepath else ""
                            file_missing = (
                                image.packed_file is None
                                and image.source == "FILE"
                                and abspath
                                and not os.path.isfile(abspath)
                            )
                            if file_missing:
                                unfixable.append(
                                    f"マテリアル『{mat.name}』が使っている画像ファイルが見つかりませんでした。"
                                    "いまは代わりに単色で書き出しています。\n"
                                    f"  探した場所: {abspath}\n"
                                    "  直すには: ①対象オブジェクトをクリックして選ぶ → "
                                    "②右側のプロパティ一覧の『マテリアル』タブ(赤い玉のアイコン)を開く → "
                                    "③画面上部を『Shading』タブに切り替え、ノード編集画面で"
                                    "『Image Texture』という箱の画像欄で正しい画像ファイルを選び直してください。"
                                )
                                flat_color = (0.8, 0.8, 0.8)
                            else:
                                image_path = matmod.resolve_image_path(image, bake_dir, mat_warnings)
                                flat_color = (1.0, 1.0, 1.0)

                    elif base["kind"] == "COMPLEX":
                        if options.get("bake_textures", True):
                            size = options.get("bake_size", 1024)
                            baked_image, path = matmod.bake_diffuse_color(context, obj, mat, size, bake_dir, mat_warnings)
                            if baked_image is not None:
                                image_path = path
                                flat_color = (1.0, 1.0, 1.0)
                                actions.append(f"マテリアル'{mat.name}'の拡散色を{size}x{size}へベイクしました")
                            else:
                                flat_color = matmod.average_color_fallback(mat)
                                unfixable.append(f"マテリアル'{mat.name}'のベイクに失敗したため単色フォールバックしました")
                        else:
                            flat_color = matmod.average_color_fallback(mat)
                            warnings.append(f"マテリアル'{mat.name}': --no-bake のため代表色の単色にフォールバックしました")
                    else:  # FLAT / NO_NODES
                        flat_color = base["flat_color"]

                    matmod.setup_mmd_material(mat, image_path, flat_color, alpha_info, mat_warnings)
                    draw_class_by_mat[mat.name] = _draw_class_of(alpha_info)
                    mat_setup[mat.name] = {
                        "kind": base["kind"],
                        "uv_node": base["uv_node"],
                        "mapping_node": base["mapping_node"],
                    }

                # UVへの焼き込みはオブジェクト(メッシュデータ)ごとの操作なので、
                # 材質の判定・設定が初回で終わっていても、全オブジェクトについて毎回行う。
                info = mat_setup[mat.name]
                if info["kind"] == "SIMPLE_IMAGE":
                    if info["uv_node"] is not None:
                        matmod.promote_uv_to_first(obj, info["uv_node"].uv_map, mat_warnings)
                    if info["mapping_node"] is not None:
                        matmod.apply_mapping_to_uv(obj, slot_index, info["mapping_node"], mat_warnings)
                        actions.append(f"オブジェクト'{obj.name}' マテリアル'{mat.name}': MappingノードのUV変換を焼き込みました")
            except Exception as exc:  # noqa: BLE001
                # オブジェクト/材質1つぶんの処理で予期しない失敗があっても、
                # 変換全体を止めずに単色フォールバックへ落として続行する。
                unfixable.append(
                    f"オブジェクト『{obj.name}』のマテリアル『{mat.name}』の処理中にエラーが発生しました: {exc}\n"
                    "  単色(灰色)にフォールバックしました。お手数ですが、このマテリアルの見た目を手動で設定し直してください。"
                )
                try:
                    matmod.setup_mmd_material(
                        mat, None, (0.8, 0.8, 0.8), {"mode": "OPAQUE", "value": 1.0, "image": None}, []
                    )
                except Exception:  # noqa: BLE001
                    pass
                draw_class_by_mat.setdefault(mat.name, DRAW_CLASS_OPAQUE)
                mat_setup.setdefault(mat.name, {"kind": "FLAT", "uv_node": None, "mapping_node": None})

            warnings.extend(mat_warnings)

    return draw_class_by_mat


# ---------------------------------------------------------------------------
# Step 3: 描画順(不透明→画像の透明部分→半透明)のための分割・名前変更
# ---------------------------------------------------------------------------

def reorder_for_draw(context, mesh_objects, draw_class_by_mat, ancestor_map, actions, warnings):
    classes_present = {draw_class_by_mat.get(s.material.name, 0) for obj in mesh_objects for s in obj.material_slots if s.material}
    if len(classes_present) <= 1:
        return mesh_objects  # 混在が無ければ並び替え不要

    result = []
    counter = 0
    for obj in list(mesh_objects):
        mats_used = {s.material.name for s in obj.material_slots if s.material}
        classes_in_obj = {draw_class_by_mat.get(m, 0) for m in mats_used}
        pieces = [obj]
        if len(classes_in_obj) > 1:
            try:
                _deselect_all(context)
                obj.select_set(True)
                _set_active(context, obj)
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.mesh.separate(type="MATERIAL")
                bpy.ops.object.mode_set(mode="OBJECT")
                pieces = list(context.selected_objects)
                ancestor = ancestor_map.get(obj.name, obj.name)
                for p in pieces:
                    ancestor_map.setdefault(p.name, ancestor)
                actions.append(f"'{obj.name}'は不透明/半透明が混在していたため材質ごとに分割しました")
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"'{obj.name}'の描画順分割に失敗しました: {exc}")
                pieces = [obj]

        for p in pieces:
            try:
                _deselect_all(context)
                p.select_set(True)
                _set_active(context, p)
                bpy.ops.object.material_slot_remove_unused()
            except Exception:
                pass
            used = [s.material.name for s in p.material_slots if s.material]
            cls = max((draw_class_by_mat.get(m, 0) for m in used), default=0)
            ancestor = ancestor_map.get(p.name, p.name)
            # Blenderのオブジェクト名はUTF-8で63バイトが上限。[:63]のような文字数での
            # 切り詰めは日本語名だとバイト数の上限よりかなり手前で切れてしまい、逆に
            # マルチバイト文字の途中で切ると壊れた名前になるため、バイト数で安全に切る。
            new_name = _truncate_utf8_safe(f"{cls:02d}_{counter:04d}_{p.name}", 63)
            counter += 1
            p.name = new_name
            # Blender側の重複回避処理等でさらに名前が変わることがあるため、
            # 必ず代入後の実際の名前(p.name)をキーにして ancestor_map を更新する。
            ancestor_map[p.name] = ancestor
            result.append(p)

    return result


# ---------------------------------------------------------------------------
# Step 4: MMDルート作成・親子付け
# ---------------------------------------------------------------------------

def build_mmd_root(context, model_name, mesh_objects, actions):
    root, armature = mmd_bridge.create_mmd_root(model_name)
    _deselect_all(context)
    for obj in mesh_objects:
        obj.select_set(True)
    armature.select_set(True)
    _set_active(context, armature)
    try:
        bpy.ops.object.parent_set(type="OBJECT", keep_transform=True)
    except Exception:  # noqa: BLE001
        pass
    # bpy.ops.object.parent_set は「選択できない」オブジェクト(hide_select=True、
    # ロックアイコン)を例外も出さずに黙ってスキップすることがある(select_set(True)
    # 自体が効かず、selected_objectsに含まれないため)。親付けできなかったものだけを
    # 直接代入で確実に親子付けする(漏れたオブジェクトがPMXから抜け落ちるのを防ぐ)。
    missed = [obj for obj in mesh_objects if obj.parent is not armature]
    for obj in missed:
        mw = obj.matrix_world.copy()
        obj.parent = armature
        obj.matrix_parent_inverse = armature.matrix_world.inverted()
        obj.matrix_world = mw
    actions.append(f"{len(mesh_objects)}個のメッシュをアーマチュアの子にしました(トランスフォーム維持)")
    return root, armature


# ---------------------------------------------------------------------------
# Step 5: パーツごとのボーン(オプション)
# ---------------------------------------------------------------------------

def build_part_bones(context, root, armature, mesh_objects, ancestor_map, actions, warnings):
    import re

    groups = {}
    for obj in mesh_objects:
        key = ancestor_map.get(obj.name, obj.name)
        groups.setdefault(key, []).append(obj)

    bpy.ops.object.mode_set(mode="OBJECT")
    _deselect_all(context)
    _set_active(context, armature)
    bpy.ops.object.mode_set(mode="EDIT")
    ebones = armature.data.edit_bones
    root_bone = ebones.get("全ての親") or next(iter(ebones), None)
    created = {}
    for key in groups:
        bone_name = _truncate_utf8_safe(re.sub(r"[\r\n]", "", key), 30) or "Part"
        base = bone_name
        i = 1
        while bone_name in ebones:
            bone_name = _truncate_utf8_safe(f"{base}_{i}", 30)
            i += 1
        b = ebones.new(bone_name)
        b.head = (0, 0, 0)
        b.tail = (0, 0, 0.3)
        if root_bone is not None:
            b.parent = root_bone
        created[key] = bone_name
    bpy.ops.object.mode_set(mode="OBJECT")

    for key, objs in groups.items():
        bone_name = created[key]
        for obj in objs:
            vg = obj.vertex_groups.get(bone_name) or obj.vertex_groups.new(name=bone_name)
            verts = list(range(len(obj.data.vertices)))
            vg.add(verts, 1.0, "REPLACE")
    actions.append(
        f"パーツ単位のボーンを{len(groups)}本作成し、各パーツをそれぞれ1本の骨に100%固定しました"
        "(なめらかに曲がる変形はしません)"
    )


# ---------------------------------------------------------------------------
# エントリポイント
# ---------------------------------------------------------------------------

def run(context, options, out_dir, model_name):
    """変換パイプライン全体を実行する。
    options: dict(include_hidden, bake_textures, bake_size, part_bones, scale)
    戻り値: レポート用データ(dict)
    """
    t0 = time.time()
    actions = []
    warnings = []
    unfixable = []

    diag = analyze.diagnose_scene(context, include_hidden=options.get("include_hidden", False))
    targets = diag["classification"]["targets"]

    # 元の「一番上の親」を記録しておく(パーツボーン用)
    ancestor_map = {}
    for e in targets:
        obj = e["object"]
        top = obj
        seen = set()
        while top.parent is not None and top.name not in seen:
            seen.add(top.name)
            top = top.parent
        ancestor_map[obj.name] = top.name

    bpy.ops.object.mode_set(mode="OBJECT") if context.mode != "OBJECT" else None

    # 非表示のまま変換対象に含めると、以降の bpy.ops.* (parent_set 等)が
    # 「選択されているが非表示」なオブジェクトを context.selected_objects に
    # 含めてくれず、こっそり取りこぼす。--include-hidden で対象にした時点で
    # このコピー上では隠す意味は無いため、ここで表示状態に戻しておく。
    # 「選択できない」(鍵アイコン/hide_select)も同じ理由で解除する。誤操作防止で
    # ロックされたオブジェクト(床など)が選択されずに親子付けから漏れ、
    # PMXから黙って抜け落ちてしまうのを防ぐ(このコピー上だけの変更で、
    # 開いている元のファイルには影響しない)。
    unhidden = 0
    unlocked = 0
    for e in targets:
        obj = e["object"]
        if obj.hide_viewport or obj.hide_get():
            obj.hide_viewport = False
            try:
                obj.hide_set(False)
            except RuntimeError:
                pass
            unhidden += 1
        if obj.hide_select:
            obj.hide_select = False
            unlocked += 1
        for coll in obj.users_collection:
            if getattr(coll, "hide_select", False):
                coll.hide_select = False
    if unhidden:
        actions.append(f"変換対象に含めた非表示オブジェクト{unhidden}個を作業コピー上で表示状態に戻しました")
    if unlocked:
        actions.append(f"選択できない(鍵)設定だったオブジェクト{unlocked}個を作業コピー上で選択可能に戻しました")

    realize_objects(context, targets, ancestor_map, actions, warnings)
    mesh_objects = collect_mesh_objects(context, targets, ancestor_map)

    if not mesh_objects:
        elapsed = time.time() - t0
        unfixable.append(
            "PMXに入れられるメッシュが見つかりませんでした。"
            "対象のオブジェクトが「非表示」「ビューレイヤーから除外」「選択できない」"
            "になっていないか確認してください。"
        )
        return {
            "ok": False,
            "pmx_path": "",
            "out_dir": out_dir,
            "elapsed": elapsed,
            "vertex_count": 0,
            "material_count": 0,
            "parts": [],
            "materials": [],
            "actions": actions,
            "warnings": warnings,
            "unfixable": unfixable,
            "excluded_hidden": [e["name"] for e in diag["classification"]["excluded_hidden"]],
            "excluded_viewlayer": [e["name"] for e in diag["classification"]["excluded_viewlayer"]],
            "info_only": [e["name"] for e in diag["classification"]["info_only"]],
            "verify": None,
        }

    draw_class_by_mat = process_materials(context, mesh_objects, options, out_dir, actions, warnings, unfixable)
    mesh_objects = reorder_for_draw(context, mesh_objects, draw_class_by_mat, ancestor_map, actions, warnings)

    root, armature = build_mmd_root(context, model_name, mesh_objects, actions)

    if options.get("part_bones", False):
        try:
            build_part_bones(context, root, armature, mesh_objects, ancestor_map, actions, warnings)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"パーツボーンの作成に失敗しました: {exc}")
    else:
        unfixable.append(
            "「パーツごとにボーンを作る」は無効です。全頂点は '全ての親' ボーン(ボーン0)に固定されます。"
            "必要であれば、サイドバーの「パーツごとにボーンを作る」にチェックを入れて"
            "(コマンドラインの場合は --part-bones を付けて)再変換してください。"
        )

    pmx_path = os.path.join(out_dir, model_name + ".pmx")
    os.makedirs(out_dir, exist_ok=True)
    export_result = mmd_bridge.export_pmx(context, pmx_path, root, options.get("scale", 12.5))

    verify_data, verify_err = mmd_bridge.read_back_pmx(pmx_path)
    if verify_err:
        warnings.append(verify_err)

    elapsed = time.time() - t0

    vertex_total = sum(len(o.data.vertices) for o in mesh_objects if o.data)

    return {
        "ok": "FINISHED" in export_result if isinstance(export_result, set) else True,
        "pmx_path": pmx_path,
        "out_dir": out_dir,
        "elapsed": elapsed,
        "vertex_count": vertex_total,
        "material_count": len(draw_class_by_mat),
        "parts": [o.name for o in mesh_objects],
        "materials": list(draw_class_by_mat.keys()),
        "actions": actions,
        "warnings": warnings,
        "unfixable": unfixable,
        "excluded_hidden": [e["name"] for e in diag["classification"]["excluded_hidden"]],
        "excluded_viewlayer": [e["name"] for e in diag["classification"]["excluded_viewlayer"]],
        "info_only": [e["name"] for e in diag["classification"]["info_only"]],
        "verify": verify_data,
    }
