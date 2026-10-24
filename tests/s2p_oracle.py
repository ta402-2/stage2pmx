# -*- coding: utf-8 -*-
"""
s2p_oracle.py
-------------
「.blend から見た正解」を、stage2pmx 本体とは別の方法で求める(テスト専用。stage2pmx のコードは使わない)。

やっていること:
    Blender の評価済みシーン(depsgraph.object_instances)を直接なめて、
    「画面に見えているジオメトリ」の三角形の数と、ワールド座標でのバウンディングボックスを
    (所有オブジェクト, 材質) ごとに集計する。
    - モディファイア適用後の形、カーブ/テキスト/メタボールのメッシュ化、GN/コレクション/パーティクルの
      インスタンス、負のスケール、複数材質、材質無しをすべて含む。
    - 「所有オブジェクト」= インスタンスなら複製元の持ち主(インスタンスを出している側)、そうでなければ自分自身
    - 「ルート」= 所有オブジェクトの一番上の親

出力の座標は Blender のワールド座標(メートル)。PMX 座標への変換は pmx_bbox() で行う
(pmx.x = x*scale, pmx.y = z*scale, pmx.z = y*scale)。
"""

import numpy as np

import bpy


def is_eye_hidden(context, obj):
    try:
        return bool(obj.hide_get(view_layer=context.view_layer))
    except RuntimeError:
        return True


def visibility_reasons(context, obj):
    """report.json の excluded.reason と同じ語彙で、隠れている理由を全部返す(空なら見えている)"""
    reasons = []
    in_layer = obj.name in context.view_layer.objects
    if not in_layer:
        reasons.append("view_layer_excluded")
    else:
        # 注意: コレクション単位の「目のアイコン」で隠れているオブジェクトは obj.hide_get() が False のまま。
        # visible_get() はコレクションの目・モニターアイコン・オブジェクトの目の全部を見てくれる。
        try:
            vis = bool(obj.visible_get(view_layer=context.view_layer))
        except RuntimeError:
            vis = False
        if is_eye_hidden(context, obj) or obj.hide_viewport or not vis:
            reasons.append("hidden")
    if obj.hide_render:
        reasons.append("render_disabled")
    if not obj.visible_camera:
        reasons.append("camera_invisible")      # レイの可視性『カメラ』オフ(影だけ落とす物など)
    return reasons


def hides_own_body(obj):
    """複製の発生元(パーティクル・頂点/面に複製)で『インスタンサーを表示』が画面かレンダーでオフ → 本体の面は正解に含めない"""
    is_instancer = len(obj.particle_systems) > 0 or obj.instance_type in ("VERTS", "FACES")
    return is_instancer and (not obj.show_instancer_for_render or not obj.show_instancer_for_viewport)


def is_visible(context, obj):
    return not visibility_reasons(context, obj)


def world_matrix(obj, _cache=None):
    """ワールド行列を自前で求める。hide_viewport で隠したオブジェクトは評価されず matrix_world が古い(単位行列のまま)ので、
    matrix_basis と親の連鎖から組み立てる(親は OBJECT タイプのみ。それ以外は matrix_world にフォールバック)"""
    cache = _cache if _cache is not None else {}
    if obj.name in cache:
        return cache[obj.name]
    if obj.parent is None:
        m = obj.matrix_basis.copy()
    elif obj.parent_type == "OBJECT":
        m = world_matrix(obj.parent, cache) @ obj.matrix_parent_inverse @ obj.matrix_basis
    else:
        m = obj.matrix_world.copy()
    cache[obj.name] = m
    return m


def top_parent(obj):
    o = obj
    while o.parent is not None:
        o = o.parent
    return o


def first_level_collection(context, obj):
    """シーン直下の第1階層コレクション名(オブジェクトが属するもの。見つからなければ None)"""
    top_names = {c.name: c for c in context.scene.collection.children}

    def contains(coll, target_name):
        if coll.name == target_name:
            return True
        return any(contains(c, target_name) for c in coll.children)

    for uc in obj.users_collection:
        if uc == context.scene.collection:
            return None
        for tn, tc in top_names.items():
            if contains(tc, uc.name):
                return tn
    return None


def _mesh_records(eo, matrix_world, owner_name, root_name, obj_name, is_instance, out):
    me = eo.to_mesh()
    try:
        if me is None or len(me.polygons) == 0:
            return
        npoly = len(me.polygons)
        nloop = len(me.loops)
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3).astype(np.float64)
        mw = np.array(matrix_world, dtype=np.float64)
        world = co @ mw[:3, :3].T + mw[:3, 3]
        loop_start = np.empty(npoly, dtype=np.int32)
        me.polygons.foreach_get("loop_start", loop_start)
        loop_total = np.empty(npoly, dtype=np.int32)
        if hasattr(me.polygons[0], "loop_total"):
            me.polygons.foreach_get("loop_total", loop_total)
        else:  # pragma: no cover
            loop_total[:] = np.diff(np.append(loop_start, nloop))
        mat_idx = np.empty(npoly, dtype=np.int32)
        me.polygons.foreach_get("material_index", mat_idx)
        vidx = np.empty(nloop, dtype=np.int32)
        me.loops.foreach_get("vertex_index", vidx)
        slots = [s.material for s in eo.material_slots]
        if not slots:
            slots = [m for m in me.materials]
        if not slots:
            names = [None]
            mat_idx[:] = 0
        else:
            names = [m.name if m is not None else None for m in slots]
            mat_idx = np.clip(mat_idx, 0, len(names) - 1)
        loop_poly = np.repeat(np.arange(npoly), loop_total)
        loop_mat = mat_idx[loop_poly]
        tris = loop_total - 2
        for mi in np.unique(mat_idx):
            sel = mat_idx == mi
            ntri = int(tris[sel].sum())
            if ntri <= 0:
                continue
            vi = np.unique(vidx[loop_mat == mi])
            pts = world[vi]
            out.append({
                "owner": owner_name, "root": root_name, "obj": obj_name, "is_instance": bool(is_instance),
                "material": names[int(mi)], "tris": ntri,
                "bbox_min": pts.min(axis=0).tolist(), "bbox_max": pts.max(axis=0).tolist(),
            })
    finally:
        eo.to_mesh_clear()


def compute_expected(context=None, include_hidden=False):
    """戻り値:
        records : [{owner, root, obj, material, tris, bbox_min, bbox_max, is_instance}]  (見えているもの)
        owners  : {owner名: root名}
        excluded: {オブジェクト名: [理由...]}   (ジオメトリを持ちうるオブジェクトのうち、隠れているもの)
        not_geometry: [ライト・カメラ等の名前]
    """
    ctx = context or bpy.context
    dg = ctx.evaluated_depsgraph_get()
    records = []
    owners = {}
    seen_direct = set()
    for inst in dg.object_instances:
        eo = inst.object
        if eo.type != "MESH":
            continue
        if inst.is_instance:
            parent = inst.parent
            owner = parent.original if parent is not None else eo.original
        else:
            owner = eo.original
        if not include_hidden and not is_visible(ctx, owner):
            continue
        if not include_hidden and not inst.is_instance and hides_own_body(owner):
            continue
        root = top_parent(owner)
        _mesh_records(eo, inst.matrix_world, owner.name, root.name, eo.original.name, inst.is_instance, records)
        owners[owner.name] = root.name
        if not inst.is_instance:
            seen_direct.add(owner.name)

    excluded = {}
    not_geometry = []
    geo_types = {"MESH", "CURVE", "SURFACE", "FONT", "META", "CURVES", "POINTCLOUD", "VOLUME", "GPENCIL", "GREASEPENCIL"}
    for obj in ctx.scene.objects:
        if obj.type in {"LIGHT", "CAMERA", "SPEAKER", "LIGHT_PROBE", "ARMATURE", "LATTICE"}:
            not_geometry.append(obj.name)
            continue
        if obj.type not in geo_types and not (obj.type == "EMPTY" and obj.instance_type == "COLLECTION"):
            continue
        r = visibility_reasons(ctx, obj)
        if r:
            excluded[obj.name] = r

    if include_hidden:
        # 隠れているメッシュ(depsgraph に乗らないもの)は素のデータから足す(モディファイア無しの単純なものだけ)
        for name in list(excluded):
            obj = bpy.data.objects.get(name)
            if obj is None or obj.type != "MESH" or obj.name in seen_direct:
                continue
            tmp = []
            class _Fake:   # to_mesh を呼べるように最小のラッパ
                pass
            me = obj.data
            if len(me.polygons) == 0:
                continue
            fake = _Fake()
            fake.to_mesh = lambda me=me: me
            fake.to_mesh_clear = lambda: None
            fake.material_slots = obj.material_slots
            fake.original = obj
            _mesh_records(fake, world_matrix(obj), obj.name, top_parent(obj).name, obj.name, False, tmp)
            records.extend(tmp)
            owners[obj.name] = top_parent(obj).name
    root_collection = {}
    origins = {}
    for r in set(owners.values()):
        ro = bpy.data.objects.get(r)
        root_collection[r] = first_level_collection(ctx, ro) if ro is not None else None
    cache = {}
    for o in bpy.data.objects:
        origins[o.name] = list(world_matrix(o, cache).translation)
    return {"records": records, "owners": owners, "excluded": excluded, "not_geometry": not_geometry,
            "root_collection": root_collection, "origins": origins}


def aggregate_by_material(records):
    """材質名(None=材質無し) -> {"tris", "bbox_min", "bbox_max"}"""
    out = {}
    for r in records:
        a = out.setdefault(r["material"], {"tris": 0, "bbox_min": [1e30] * 3, "bbox_max": [-1e30] * 3})
        a["tris"] += r["tris"]
        a["bbox_min"] = [min(a["bbox_min"][i], r["bbox_min"][i]) for i in range(3)]
        a["bbox_max"] = [max(a["bbox_max"][i], r["bbox_max"][i]) for i in range(3)]
    return out


def aggregate_by_root(records):
    """root名 -> {"tris", "materials": {材質名: tris}, "bbox_min", "bbox_max", "owners": set}"""
    out = {}
    for r in records:
        a = out.setdefault(r["root"], {"tris": 0, "materials": {}, "bbox_min": [1e30] * 3, "bbox_max": [-1e30] * 3, "owners": set()})
        a["tris"] += r["tris"]
        a["materials"][r["material"]] = a["materials"].get(r["material"], 0) + r["tris"]
        a["bbox_min"] = [min(a["bbox_min"][i], r["bbox_min"][i]) for i in range(3)]
        a["bbox_max"] = [max(a["bbox_max"][i], r["bbox_max"][i]) for i in range(3)]
        a["owners"].add(r["owner"])
    return out


def pmx_bbox(bmin, bmax, scale=12.5):
    """Blender ワールドの bbox -> PMX 座標の bbox。pmx = (x, z, y) * scale"""
    lo = [bmin[0] * scale, bmin[2] * scale, bmin[1] * scale]
    hi = [bmax[0] * scale, bmax[2] * scale, bmax[1] * scale]
    return lo, hi
