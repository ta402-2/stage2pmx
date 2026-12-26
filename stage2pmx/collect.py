# -*- coding: utf-8 -*-
"""
collect.py
----------
シーンから「PMX に入る形」を集める。

v0.1 は「実体化（Make Instances Real / Convert to Mesh）してから MMD Tools に渡す」方式だったが、
v0.2 は依存グラフ(depsgraph)の object_instances を直接読む。これで

  - ジオメトリノードのインスタンス・コレクションインスタンス・パーティクルのインスタンス
  - カーブ・テキスト・メタボール・サーフェス（評価後のメッシュ）
  - モディファイア適用後の形、負のスケール、親子の入れ子

が、シーンを一切いじらずに（実体化せずに）そのまま取れる。インスタンスは「同じ形 + 配置」として扱うので、
草 1000 本のような繰り返しも軽い。

ここでは Blender のデータを numpy 配列（Geometry）と配置（Placement）に落とすところまで。
座標変換や PMX の材質への割り当ては build.py が行う。
"""

import os
import traceback

import bpy
import numpy as np

from . import materials as M
from .i18n import T

GEOM_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
_NONMESH_GEOM = {"CURVE", "SURFACE", "META", "FONT"}

# ヘアカーブ(新しいヘア。Curves オブジェクト)は、PMX に線を描く方法が無いので、細い三角柱のメッシュにして入れる。
HAIR_VERTEX_BUDGET = 400_000        # ヘア全部で作ってよい頂点の目安。1本あたりの点の数をこれに合わせて減らす
HAIR_MIN_POINTS = 2                 # 1本あたりの点の数の下限(2点=まっすぐな三角柱)
HAIR_MAX_POINTS = 8                 # 上限
HAIR_PROFILE_SIDES = 3              # 断面の角の数(三角形。どの方向から見ても見える最小の形)
HAIR_DEFAULT_RADIUS = 0.01          # 元のデータに太さ(radius)が無いときの半径(m)
HAIR_TMP_PREFIX = "s2p_hair_tmp_"


# ---------------------------------------------------------------------------
# データの入れ物
# ---------------------------------------------------------------------------

class Geometry:
    """1つの形（ローカル座標）。インスタンスは同じ Geometry を共有する。"""

    def __init__(self, key, name):
        self.key = key
        self.name = name
        self.owner = name              # 最初に見つかった持ち主（元オブジェクト名）
        self.co = None                 # (V,3) float32
        self.loop_vert = None          # (L,) int32
        self.loop_nrm = None           # (L,3) float32
        self.tri_loops = None          # (T,3) int32
        self.tri_mat = None            # (T,) int32（スロット番号。範囲外は丸めた値）
        self.uv = {}                   # UV名 -> (L,2) float32
        self.uv_default = None
        self.slots = []                # スロットの Material | None（元のデータ）
        self.bake_mesh = None          # ベイク用に残した使い捨てメッシュ
        self.first_matrix = None
        self.hair = None               # ヘアカーブから作った形のとき {"length": 毛の平均の長さ, "thickness": 太さ}(ベイクで Hair Info の値の代わりにする)
        self._used = None

    def used_slots(self):
        if self._used is None:
            self._used = [int(s) for s in np.unique(self.tri_mat)]
        return self._used

    def material_of(self, slot):
        if 0 <= slot < len(self.slots):
            return self.slots[slot]
        return None

    @property
    def vertex_count(self):
        return 0 if self.co is None else len(self.co)

    @property
    def tri_count(self):
        return 0 if self.tri_loops is None else len(self.tri_loops)


class Placement:
    """Geometry を置いたもの。matrix はワールド行列（4x4）。owner は持ち主（元オブジェクト名）。"""

    __slots__ = ("key", "matrix", "owner", "is_instance", "owner_ref", "owner_id", "noshadow")

    def __init__(self, key, matrix, owner, is_instance, ref=None, noshadow=False):
        self.key = key
        self.matrix = matrix
        self.owner = owner
        self.is_instance = is_instance
        self.owner_ref = ref                                     # 持ち主の元オブジェクト(別ファイルからリンクした同名の別物を区別するため)
        self.owner_id = ref.name_full if ref is not None else owner
        self.noshadow = bool(noshadow)                           # オブジェクトの『可視性 → 影』がオフ(影を落とさない)


class Collected:
    def __init__(self):
        self.geoms = {}            # key -> Geometry
        self.placements = []       # [Placement]
        self.excluded = []         # [{"object","reason"}]
        self.skipped_owners = {}   # 持ち主名 -> 理由（インスタンスごと除外）
        self.skipped_sources = {}  # コレクションインスタンスの中身で、レンダー無効・カメラから見えない設定のため除いたオブジェクト名 -> 理由
        self.hidden_bodies = {}    # 複製(パーティクル等)の発生元で、本体を表示しない設定のため本体の面だけ除いたオブジェクト名 -> 理由
        self.volume_only = []      # ボリューム(霧・光線)だけの材質しか持たないため、入れなかったオブジェクト名
        self.hair_info = {}        # ヘアカーブ(Curves オブジェクト)を細い三角柱のメッシュにして入れたもの: 名前 -> {"strands","points_in","points_out","radius","radius_from_data","faces"}
        self.hair_failed = {}      # メッシュにできなかったヘアカーブ: 名前 -> 理由(文)
        self.view_render_diff = {} # 持ち主名 -> [「画面」と「レンダー」で設定が違うモディファイアの説明]
        self.object_order = {}     # 元オブジェクト名 -> scene.objects の順番
        self.camera_matrix = None
        self.owner_stats = {}      # 持ち主名 -> {"type", "kinds": {複製の種類: 個数}, "neg": 負スケールの配置数, "source_names"}
        self.stats = {"lights": 0, "cameras": 0, "instances": 0, "no_faces": [], "wire_display": []}
        self.unhid = False


# ---------------------------------------------------------------------------
# リンク切れのライブラリ
# ---------------------------------------------------------------------------

def _abs(path):
    try:
        return os.path.normpath(bpy.path.abspath(path))
    except Exception:  # noqa: BLE001
        return str(path)


def report_missing_libraries(notes):
    """別の .blend からリンクしているのに、そのファイルが見つからないとき、黙って消えないよう手作業として知らせる。"""
    try:
        libs = list(bpy.data.libraries)
    except Exception:  # noqa: BLE001
        return
    for lib in libs:
        try:
            missing = bool(getattr(lib, "is_missing", False)) or not os.path.isfile(bpy.path.abspath(lib.filepath))
        except Exception:  # noqa: BLE001
            missing = bool(getattr(lib, "is_missing", False))
        if not missing:
            continue
        n_obj = sum(1 for o in bpy.data.objects if o.library == lib)
        n_col = sum(1 for c in bpy.data.collections if c.library == lib)
        n_mat = sum(1 for m in bpy.data.materials if m.library == lib)
        if n_obj + n_col + n_mat == 0:
            continue
        notes.need_manual(
            T("The linked file '%s' was not found. The %d object(s), %d collection(s) and %d material(s) "
              'loaded from it will be missing from the PMX or turn gray.\n  How to fix: (1) Put the linked '
              '.blend back where it was, or set its location with File > External Data > Find Missing Files in '
              'the Blender menu, then (2) save the .blend and convert again.') % (_abs(lib.filepath), n_obj, n_col, n_mat)
        )


# ---------------------------------------------------------------------------
# 見えている・いないの判定
# ---------------------------------------------------------------------------

class _CollFlags(set):
    """レンダー無効(カメラのアイコン)で『出口の無い』コレクション名の集合(集合そのものがそれ)。
    reachable = シーンから辿れるコレクション名 / holdout = ホールドアウトのコレクション名(ビューレイヤーごとの設定)。"""
    reachable = frozenset()
    holdout = frozenset()


def _collection_hide_render_set(scene, view_layer=None):
    """レンダー無効(カメラアイコン)で、シーンから辿るどの経路でもふさがれているコレクション名の集合(親から継承)。
    同じコレクションを2か所にリンクしていて片方だけレンダー無効なら、Blender はレンダーするので、集合には入れない。"""
    reach_all = set()
    reach_open = set()

    def rec(coll, inherited):
        flag = inherited or bool(coll.hide_render)
        reach_all.add(coll.name)
        if not flag:
            reach_open.add(coll.name)
        for c in coll.children:
            rec(c, flag)

    rec(scene.collection, False)
    out = _CollFlags(reach_all - reach_open)
    out.reachable = frozenset(reach_all)
    # ホールドアウト(ビューレイヤーのコレクションごとの設定。子へ継承される)
    holdout = set()
    try:
        vl = view_layer or bpy.context.view_layer

        def rec_lc(lc, inherited):
            flag = inherited or bool(getattr(lc, "holdout", False))
            if flag:
                holdout.add(lc.collection.name)
            for c in lc.children:
                rec_lc(c, flag)

        rec_lc(vl.layer_collection, False)
    except Exception:  # noqa: BLE001
        pass
    out.holdout = frozenset(holdout)
    return out


def hide_reason(ob, vl, hide_render_colls):
    """None=見えている / 'view_layer_excluded' / 'hidden' / 'render_disabled' / 'camera_invisible' / 'holdout'"""
    if ob.name not in vl.objects:
        return "view_layer_excluded"
    try:
        eye = ob.hide_get(view_layer=vl)
    except (RuntimeError, TypeError):
        eye = True
    if eye or ob.hide_viewport:
        return "hidden"
    try:
        if not ob.visible_get(view_layer=vl):
            return "hidden"
    except (RuntimeError, TypeError):
        pass
    if ob.hide_render:
        return "render_disabled"
    # 2つ以上のコレクションに入っているオブジェクトは、シーンから辿れる入れ先のどれか1つでもレンダー有効なら描かれる。全部ふさがれているときだけ無効
    reach = getattr(hide_render_colls, "reachable", None)
    users = [c for c in ob.users_collection if (reach is None or c.name in reach)]
    if users and all(c.name in hide_render_colls for c in users):
        return "render_disabled"
    if not getattr(ob, "visible_camera", True):
        return "camera_invisible"      # レイの可視性『カメラ』オフ(影だけ落とす物など。レンダーには写らない)
    if getattr(ob, "is_holdout", False):
        return "holdout"               # ホールドアウト(レンダーでは穴になる物。PMX には入れない)
    hold = getattr(hide_render_colls, "holdout", None)
    if hold and any(c.name in hold for c in ob.users_collection):
        return "holdout"
    return None


def _is_instancer(ob):
    """パーティクルや『頂点/面に複製』で、ほかの形を複製して置くオブジェクトか。"""
    try:
        if len(ob.particle_systems) > 0:
            return True
    except Exception:  # noqa: BLE001
        pass
    return getattr(ob, "instance_type", "NONE") in ("VERTS", "FACES")


def hides_own_body(ob):
    """複製の発生元(エミッタなど)で、オブジェクトのプロパティ『可視性 → インスタンサーを表示』がオフか。
    オフのとき Blender は発生元の本体を描かず、複製した形だけを描く(画面・レンダーのどちらかがオフなら本体は出さない方針)。"""
    if not _is_instancer(ob):
        return False
    return (not getattr(ob, "show_instancer_for_render", True)) or (not getattr(ob, "show_instancer_for_viewport", True))


def unhide_all(context):
    """作業コピー上で、隠したもの・除外したものを全部見える状態にする（--include-hidden）。"""
    scene = context.scene
    vl = context.view_layer

    def rec(lc):
        try:
            lc.exclude = False
            lc.hide_viewport = False
        except Exception:  # noqa: BLE001
            pass
        try:
            lc.collection.hide_viewport = False
            lc.collection.hide_render = False
        except Exception:  # noqa: BLE001
            pass
        for c in lc.children:
            rec(c)

    rec(vl.layer_collection)
    vl.update()
    for ob in scene.objects:
        try:
            ob.hide_viewport = False
            ob.hide_render = False
            ob.hide_set(False)
        except Exception:  # noqa: BLE001
            pass
        for prop in ("visible_camera", "show_instancer_for_render", "show_instancer_for_viewport"):
            try:
                setattr(ob, prop, True)
            except Exception:  # noqa: BLE001
                pass
    vl.update()


def _add_collection_sources(coll, names, seen):
    """コレクション内のオブジェクトを、入れ子のコレクションインスタンスの先まで含めて集める。"""
    if coll is None or coll.name in seen:
        return
    seen.add(coll.name)
    for o in coll.all_objects:
        names.add(o.name)
        if o.type == "EMPTY" and o.instance_type == "COLLECTION":
            _add_collection_sources(o.instance_collection, names, seen)


def _instance_source_names(scene, vl, hide_render_colls):
    """「表に出ていないが、複製の元として使われている」オブジェクト名（除外リストから外すため）。"""
    names = set()
    seen = set()
    for ob in scene.objects:
        if hide_reason(ob, vl, hide_render_colls) is not None:
            continue
        if ob.type == "EMPTY" and ob.instance_type == "COLLECTION":
            _add_collection_sources(ob.instance_collection, names, seen)
        for mod in getattr(ob, "modifiers", []):
            if mod.type != "NODES" or mod.node_group is None:
                continue
            for node in _walk_nodes(mod.node_group):
                if node.bl_idname == "GeometryNodeObjectInfo":
                    o = node.inputs[0].default_value if len(node.inputs) else None
                    if o is not None:
                        names.add(o.name)
                elif node.bl_idname == "GeometryNodeCollectionInfo":
                    c = node.inputs[0].default_value if len(node.inputs) else None
                    _add_collection_sources(c, names, seen)
        for psys in getattr(ob, "particle_systems", []):
            st = psys.settings
            if st is None:
                continue
            if st.render_type == "OBJECT" and st.instance_object is not None:
                names.add(st.instance_object.name)
            elif st.render_type == "COLLECTION":
                _add_collection_sources(st.instance_collection, names, seen)
    return names


def _walk_nodes(tree, _seen=None):
    if _seen is None:
        _seen = set()
    if tree.name in _seen:
        return
    _seen.add(tree.name)
    for n in tree.nodes:
        yield n
        if n.bl_idname == "GeometryNodeGroup" and getattr(n, "node_tree", None) is not None:
            yield from _walk_nodes(n.node_tree, _seen)


# ---------------------------------------------------------------------------
# メッシュの取り出し
# ---------------------------------------------------------------------------

def _corner_normals(me, n_loops):
    buf = np.empty(n_loops * 3, dtype=np.float32)
    if hasattr(me, "corner_normals"):
        me.corner_normals.foreach_get("vector", buf)
    else:  # Blender 4.0 以前
        me.calc_normals_split()
        me.loops.foreach_get("normal", buf)
    return buf.reshape(n_loops, 3)


def _read_uv(me, layer):
    n = len(me.loops)
    arr = np.empty(n * 2, dtype=np.float32)
    try:
        layer.uv.foreach_get("vector", arr)
    except Exception:  # noqa: BLE001
        layer.data.foreach_get("uv", arr)
    return arr.reshape(n, 2)


def _orig(idb):
    return getattr(idb, "original", idb) if idb is not None else None


def _orig_mat_volume_only(mat):
    """材質が、表面が無くボリューム(霧・光線)だけでできているか。"""
    if mat is None:
        return False
    try:
        return bool(M.info_for(_orig(mat)).volume_only)
    except Exception:  # noqa: BLE001
        return False


def _extract(ob, key, name, keep_bake_mesh_pred):
    """評価済みオブジェクト ob から Geometry を作る。面が無ければ None。
    keep_bake_mesh_pred(slots, used_slots) が True なら、ベイク用の使い捨てメッシュも作る。"""
    me = ob.to_mesh()
    if me is None:
        return None
    try:
        if len(me.polygons) == 0 or len(me.vertices) == 0:
            return None
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if nt == 0:
            return None
        n_loops = len(me.loops)
        g = Geometry(key, name)
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        g.co = co.reshape(-1, 3)
        lv = np.empty(n_loops, dtype=np.int32)
        me.loops.foreach_get("vertex_index", lv)
        g.loop_vert = lv
        g.loop_nrm = _corner_normals(me, n_loops)
        tl = np.empty(nt * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("loops", tl)
        g.tri_loops = tl.reshape(nt, 3)
        tm = np.empty(nt, dtype=np.int32)
        me.loop_triangles.foreach_get("material_index", tm)

        slots = [_orig(s.material) for s in ob.material_slots]
        if not slots:
            slots = [_orig(m) for m in me.materials]
        g.slots = slots
        nslots = max(1, len(slots))
        g.tri_mat = np.clip(tm, 0, nslots - 1).astype(np.int32)

        for layer in me.uv_layers:
            g.uv[layer.name] = _read_uv(me, layer)
        if me.uv_layers:
            act = [l.name for l in me.uv_layers if getattr(l, "active_render", False)]
            g.uv_default = act[0] if act else (me.uv_layers.active.name if me.uv_layers.active else me.uv_layers[0].name)
    finally:
        ob.to_mesh_clear()

    if keep_bake_mesh_pred is not None and keep_bake_mesh_pred(g):
        try:
            g.bake_mesh = bpy.data.meshes.new_from_object(ob)
            if len(g.bake_mesh.loops) != len(g.loop_vert):
                bpy.data.meshes.remove(g.bake_mesh)
                g.bake_mesh = None
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            g.bake_mesh = None
    return g


# ---------------------------------------------------------------------------
# ヘアカーブ(Curves オブジェクト)をメッシュにする
# ---------------------------------------------------------------------------

def _hair_counts(ob):
    """(曲線の本数, 点の総数, 太さ(radius)属性の平均 or None, 毛の平均の長さ, 1本の最大の点の数)。読めなければ (0, 0, None, 0.0, 0)。"""
    try:
        d = ob.data
        n = len(d.curves)
        npts = len(d.points)
        rad = None
        a = d.attributes.get("radius")
        if a is not None and npts:
            buf = np.empty(npts, dtype=np.float32)
            a.data.foreach_get("value", buf)
            rad = float(buf.mean())
        max_pts = (npts // n) if n else 0
        try:
            lens = np.empty(n, dtype=np.int32)
            d.curves.foreach_get("points_length", lens)
            max_pts = int(lens.max()) if n else 0
        except Exception:  # noqa: BLE001
            pass
        length = 0.0
        if n and npts and npts % n == 0:
            # 1本あたりの点の数がそろっているとき(ふつうのヘア)は、折れ線の長さの平均を出す
            pos = np.empty(npts * 3, dtype=np.float32)
            d.attributes["position"].data.foreach_get("vector", pos)
            seg = pos.reshape(n, npts // n, 3)
            if seg.shape[1] >= 2:
                length = float(np.linalg.norm(np.diff(seg, axis=1), axis=2).sum(axis=1).mean())
        return n, npts, rad, length, max_pts
    except Exception:  # noqa: BLE001
        return 0, 0, None, 0.0, 0


def _hair_node_tree(src, count, radius, material, poly=False):
    """Object Info(元のヘア) → [Resample または 折れ線化] → [Set Curve Radius] → Curve to Mesh(三角形の断面) → [Set Material] のジオメトリノード。
    poly=True: 点を減らす必要が無いので、元の制御点をそのまま折れ線でつなぐ(Set Spline Type=Poly。制御点の位置が変わらない)。"""
    ng = bpy.data.node_groups.new(HAIR_TMP_PREFIX + "tree", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = ng.nodes
    out = n.new("NodeGroupOutput")
    oi = n.new("GeometryNodeObjectInfo")
    oi.transform_space = "RELATIVE"
    oi.inputs["Object"].default_value = src
    last = oi.outputs["Geometry"]
    if poly:
        st = n.new("GeometryNodeCurveSplineType")
        st.spline_type = "POLY"
        ng.links.new(last, st.inputs["Curve"])
        last = st.outputs["Curve"]
    else:
        rs = n.new("GeometryNodeResampleCurve")
        try:
            rs.mode = "COUNT"            # 4.2 まで(5.x では『モード』が入力ソケットになり、既定が『数』)
        except Exception:  # noqa: BLE001
            pass
        rs.inputs["Count"].default_value = int(count)
        ng.links.new(last, rs.inputs["Curve"])
        last = rs.outputs["Curve"]
    prof = n.new("GeometryNodeCurvePrimitiveCircle")
    prof.inputs["Resolution"].default_value = int(HAIR_PROFILE_SIDES)
    prof.inputs["Radius"].default_value = 1.0
    c2m = n.new("GeometryNodeCurveToMesh")
    if "Scale" in c2m.inputs:
        # Blender 5.x: Curve to Mesh は、曲線の太さ(radius)を自動では使わず、『スケール』の入力で断面の大きさを決める
        # (太さが無いヘアは固定の半径、あるヘアは radius 属性をそのままつなぐ)
        if radius is not None:
            c2m.inputs["Scale"].default_value = float(radius)
        else:
            na = n.new("GeometryNodeInputNamedAttribute")
            na.data_type = "FLOAT"
            na.inputs["Name"].default_value = "radius"
            ng.links.new(na.outputs["Attribute"], c2m.inputs["Scale"])
    elif radius is not None:
        # Blender 4.x: 曲線の radius 属性が断面の大きさになる。太さが無いヘアだけ、固定の半径を書き込む
        sr = n.new("GeometryNodeSetCurveRadius")
        sr.inputs["Radius"].default_value = float(radius)
        ng.links.new(last, sr.inputs["Curve"])
        last = sr.outputs["Curve"]
    ng.links.new(last, c2m.inputs["Curve"])
    ng.links.new(prof.outputs["Curve"], c2m.inputs["Profile Curve"])
    last = c2m.outputs["Mesh"]
    if material is not None:
        sm = n.new("GeometryNodeSetMaterial")
        sm.inputs["Material"].default_value = material
        ng.links.new(last, sm.inputs["Geometry"])
        last = sm.outputs["Geometry"]
    ng.links.new(last, out.inputs["Geometry"])
    return ng


def _convert_hair_objects(context, scene, objs, need_bake, col, notes):
    """ヘアカーブ(Curves オブジェクト)objs を、使い捨てのジオメトリノード(Curve to Mesh)でメッシュにして col に入れる。
    シーンのオブジェクトは変えない(使い捨てのオブジェクトを作って、終わったら消す)。"""
    vl = context.view_layer
    stats = {}
    total_strands = 0
    for ob in objs:
        n, npts, rad, length, max_pts = _hair_counts(ob)
        stats[ob.name] = (n, npts, rad, length, max_pts)
        total_strands += n
    tmp_objs = []
    tmp_trees = []
    tmp_meshes = []
    plans = {}
    try:
        for ob in objs:
            n, npts, rad, length, max_pts = stats[ob.name]
            if n <= 0 or npts <= 0:
                col.hair_failed[ob.name] = T('It has no curves')
                continue
            avg_pts = npts / float(n)
            # 頂点の目安(HAIR_VERTEX_BUDGET)に収まるよう、1本あたりの点の数を決める(全ヘア共通)
            k = int(HAIR_VERTEX_BUDGET // max(1, total_strands * HAIR_PROFILE_SIDES))
            k = max(HAIR_MIN_POINTS, min(HAIR_MAX_POINTS, k, int(np.ceil(avg_pts))))
            poly = max_pts <= k          # 元の点の数が k 以下なら、点を減らさず、元の制御点をそのまま折れ線にする
            if poly:
                k = max(HAIR_MIN_POINTS, max_pts)
            from_data = rad is not None and rad > 1e-6
            radius = None if from_data else HAIR_DEFAULT_RADIUS
            mats = [s.material for s in ob.material_slots]
            one_mat = [m for m in mats if m is not None]
            mat = one_mat[0] if (len(mats) == 1 and len(one_mat) == 1) else None
            try:
                tree = _hair_node_tree(ob, k, radius, mat, poly=poly)
            except Exception as exc:  # noqa: BLE001
                col.hair_failed[ob.name] = T('Could not create the geometry nodes (%s)') % exc
                continue
            tmp_trees.append(tree)
            me = bpy.data.meshes.new(HAIR_TMP_PREFIX + "mesh")
            for m in mats:
                me.materials.append(m)
            tmp_meshes.append(me)
            tmp = bpy.data.objects.new(HAIR_TMP_PREFIX + ob.name[:40], me)
            scene.collection.objects.link(tmp)
            tmp.matrix_world = ob.matrix_world.copy()
            md = tmp.modifiers.new("s2p_hair", "NODES")
            md.node_group = tree
            tmp_objs.append((ob, tmp))
            plans[ob.name] = (n, npts, k, rad if from_data else HAIR_DEFAULT_RADIUS, from_data, length)
        if tmp_objs:
            vl.update()
            dg = context.evaluated_depsgraph_get()
            for ob, tmp in tmp_objs:
                n, npts, k, radius, from_data, length = plans[ob.name]
                try:
                    ev = tmp.evaluated_get(dg)
                    g = _extract(ev, ("hair", ob.name), ob.name, need_bake)
                except Exception as exc:  # noqa: BLE001
                    traceback.print_exc()
                    col.hair_failed[ob.name] = T('Could not convert it to a mesh (%s)') % exc
                    continue
                if g is None:
                    col.hair_failed[ob.name] = T('Converting it to a mesh produced no faces')
                    continue
                g.owner = ob.name
                g.hair = {"length": float(length), "thickness": 2.0 * float(radius)}
                mw = np.array(ob.matrix_world, dtype=np.float64)
                g.first_matrix = mw
                col.geoms[g.key] = g
                col.placements.append(Placement(g.key, mw, ob.name, False, ref=ob, noshadow=not getattr(ob, "visible_shadow", True)))
                col.owner_stats.setdefault(ob.name, {"type": "CURVES", "kinds": {}, "neg": 0, "sources": set()})
                col.hair_info[ob.name] = {"strands": n, "points_in": round(npts / float(n), 1), "points_out": k, "radius": float(radius),
                                          "radius_from_data": bool(from_data), "faces": int(g.tri_count), "vertices": int(g.vertex_count)}
    finally:
        for ob, tmp in tmp_objs:
            try:
                tmp.select_set(False)
            except Exception:  # noqa: BLE001
                pass
            try:
                bpy.data.objects.remove(tmp, do_unlink=True)
            except Exception:  # noqa: BLE001
                pass
        for me in tmp_meshes:
            try:
                bpy.data.meshes.remove(me)
            except Exception:  # noqa: BLE001
                pass
        for t in tmp_trees:
            try:
                bpy.data.node_groups.remove(t)
            except Exception:  # noqa: BLE001
                pass
        try:
            vl.update()
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------

def collect(context, opts, notes, want_bake_meshes):
    """シーンを集める。want_bake_meshes=True のとき、COMPLEX 材質を持つ形はベイク用メッシュも残す。"""
    scene = context.scene
    vl = context.view_layer
    col = Collected()
    report_missing_libraries(notes)

    if bpy.context.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:  # noqa: BLE001
            pass

    hide_render_colls = _collection_hide_render_set(scene)
    col.object_order = {ob.name: i for i, ob in enumerate(scene.objects)}

    # 除外判定は「隠す前」に行う（include_hidden で解除する前の状態が、利用者の見えている状態）
    pre_reason = {ob.name: hide_reason(ob, vl, hide_render_colls) for ob in scene.objects}
    sources = _instance_source_names(scene, vl, hide_render_colls)

    if opts.include_hidden:
        unhide_all(context)
        col.unhid = True

    if scene.camera is not None:
        col.camera_matrix = np.array(scene.camera.matrix_world, dtype=np.float64)

    def need_bake(g):
        if not want_bake_meshes:
            return False
        for s in g.used_slots():
            m = g.material_of(s)
            if m is not None and M.info_for(m).kind == M.KIND_COMPLEX:
                return True
        return False

    dg = context.evaluated_depsgraph_get()
    deferred = []                 # メッシュ成分が来なかったカーブ系オブジェクト名
    mesh_owner_seen = set()

    empty_keys = set()
    volume_keys = set()
    failed_owners = set()
    ignored = {}

    def process(inst, ob, t, is_inst):
        if is_inst:
            parent = inst.parent
            owner_ob = _orig(parent) if parent is not None else _orig(ob)
        else:
            owner_ob = _orig(ob)
        owner = owner_ob.name

        reason = pre_reason.get(owner)
        if reason is not None and not opts.include_hidden:
            col.skipped_owners[owner] = reason
            return
        if is_inst and not opts.include_hidden and owner_ob.type == "EMPTY" and owner_ob.instance_type == "COLLECTION":
            # コレクションインスタンスの中身は、元オブジェクト自身のレンダー無効(カメラのアイコン)も守る(当たり判定用の仮の形などを入れない)。
            # ジオメトリノードの Object Info や パーティクルの元オブジェクトは、レンダー無効でも複製された形は描かれるので対象外。
            src = _orig(ob)
            if src is not None and (src.hide_render or not getattr(src, "visible_camera", True)) and src is not owner_ob:
                col.skipped_sources[src.name] = "render_disabled" if src.hide_render else "camera_invisible"
                return
        if not is_inst and not opts.include_hidden and hides_own_body(owner_ob):
            # パーティクルなどの発生元(エミッタ)の本体。『インスタンサーを表示』オフなので、本体の面は入れない(複製した形だけが入る)
            col.hidden_bodies[owner] = "emitter_hidden"
            return

        if ob.data is None:
            return
        mats = tuple((_orig(s.material).as_pointer() if s.material is not None else 0) for s in ob.material_slots)
        key = (ob.data.as_pointer(), mats)
        if key in empty_keys:
            return
        if key in volume_keys:
            if owner not in col.volume_only:
                col.volume_only.append(owner)
            return
        g = col.geoms.get(key)
        if g is None:
            if mats and all(_orig_mat_volume_only(s.material) for s in ob.material_slots):
                # ボリューム(霧・光線の箱)だけの物は、PMX では何も表せない(透明な箱が残るだけ)ので入れない
                volume_keys.add(key)
                if owner not in col.volume_only:
                    col.volume_only.append(owner)
                return
            g = _extract(ob, key, ob.original.name if not is_inst else owner, need_bake)
            if g is None:
                empty_keys.add(key)
                col.stats["no_faces"].append(owner)
                return
            g.owner = owner
            g.first_matrix = np.array(inst.matrix_world, dtype=np.float64)
            col.geoms[key] = g
        if not is_inst and owner_ob.display_type in ("WIRE", "BOUNDS") and owner not in col.stats["wire_display"]:
            col.stats["wire_display"].append(owner)
        mesh_owner_seen.add(owner)
        mw = np.array(inst.matrix_world, dtype=np.float64)
        try:
            noshadow = (not owner_ob.visible_shadow) or (not _orig(ob).visible_shadow)
        except Exception:  # noqa: BLE001
            noshadow = False
        col.placements.append(Placement(key, mw, owner, is_inst, ref=owner_ob, noshadow=noshadow))
        st = col.owner_stats.setdefault(owner, {"type": owner_ob.type, "kinds": {}, "neg": 0, "sources": set()})
        if np.linalg.det(mw[:3, :3]) < 0:
            st["neg"] += 1
        if is_inst:
            col.stats["instances"] += 1
            if getattr(inst, "particle_system", None) is not None:
                kind = "パーティクルの複製"  # noqa: i18n
            elif owner_ob.type == "EMPTY" and owner_ob.instance_type == "COLLECTION":
                kind = "コレクションインスタンス"  # noqa: i18n
                if owner_ob.instance_collection is not None:
                    st["sources"].add(owner_ob.instance_collection.name)
            elif any(m.type == "NODES" for m in getattr(owner_ob, "modifiers", [])):
                kind = "ジオメトリノードのインスタンス"  # noqa: i18n
            elif owner_ob.type in _NONMESH_GEOM:
                kind = None   # カーブ等がメッシュとして届いただけ（複製ではない）
            else:
                kind = "頂点/面の複製"  # noqa: i18n
            if kind:
                st["kinds"][kind] = st["kinds"].get(kind, 0) + 1

    for inst in dg.object_instances:
        ob = inst.object
        t = ob.type
        is_inst = bool(inst.is_instance)

        if not is_inst and t in _NONMESH_GEOM:
            # カーブ・テキスト等は、評価後のメッシュが別のインスタンス(MESH)として届く（成分）。
            # 届かなかったときだけ後でこのオブジェクトを直接メッシュ化する。
            deferred.append(ob.original.name)
            continue
        if t != "MESH":
            if is_inst and t in ("CURVES", "POINTCLOUD", "VOLUME", "GREASEPENCIL"):
                p = inst.parent
                ignored.setdefault(_orig(p).name if p is not None else ob.name, set()).add(t)
            continue
        try:
            process(inst, ob, t, is_inst)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            who = ob.name
            if who not in failed_owners:
                failed_owners.add(who)
                notes.warn(T("Could not read the shape of '%s' (this part will not be in the PMX): %s") % (who, exc))

    for owner, types in ignored.items():
        notes.warn(T("'%s' makes %s, which will not be in the PMX (not a mesh)") % (owner, T(' and ').join(sorted(types))))

    # 成分が来なかったカーブ系
    for name in deferred:
        if name in mesh_owner_seen:
            continue
        orig = bpy.data.objects.get(name)
        if orig is None:
            continue
        if not opts.include_hidden and pre_reason.get(name) is not None:
            col.skipped_owners[name] = pre_reason[name]
            continue
        try:
            ev = orig.evaluated_get(dg)
            g = _extract(ev, ("direct", name), name, need_bake)
        except Exception as exc:  # noqa: BLE001
            g = None
            notes.warn(T("Could not convert '%s' to a mesh: %s") % (name, exc))
        if g is None:
            col.stats["no_faces"].append(name)
            continue
        g.owner = name
        g.first_matrix = np.array(orig.matrix_world, dtype=np.float64)
        col.geoms[g.key] = g
        col.placements.append(Placement(g.key, np.array(orig.matrix_world, dtype=np.float64), name, False, ref=orig,
                                        noshadow=not getattr(orig, "visible_shadow", True)))
        st = col.owner_stats.setdefault(name, {"type": orig.type, "kinds": {}, "neg": 0, "sources": set()})

    # ヘアカーブ(新しいヘア。Curves オブジェクト)。評価後にメッシュが届かないので、細い三角柱のメッシュにして入れる
    hair_objs = []
    for ob in scene.objects:
        if ob.type != "CURVES" or ob.name in mesh_owner_seen:
            continue
        if not opts.include_hidden and pre_reason.get(ob.name) is not None:
            col.skipped_owners[ob.name] = pre_reason[ob.name]
            continue
        hair_objs.append(ob)
    if hair_objs:
        _convert_hair_objects(context, scene, hair_objs, need_bake, col, notes)

    # ヘア(パスで描く毛)は PMX に入らない
    for name in sorted(mesh_owner_seen):
        ob = bpy.data.objects.get(name)
        if ob is None:
            continue
        nhair = 0
        for psys in getattr(ob, "particle_systems", []):
            st = psys.settings
            if st is not None and st.type == "HAIR" and st.render_type == "PATH":
                nhair += int(getattr(st, "count", 0))
        if nhair:
            notes.warn(
                T("The hair on '%s' (%d particle hair strands) will not be in the PMX (it is drawn as lines). To include the hair, in the particle system's 'Render' panel set 'Render As' to 'Object' and choose the object to use for one strand in 'Instance Object'") % (name, nhair)
            )

    # ---- 除外リスト ----
    seen_owners = {p.owner for p in col.placements}
    if not opts.include_hidden and col.skipped_sources:
        sources = sources - set(col.skipped_sources)
    listed = set()

    for ob in scene.objects:
        if ob.name in seen_owners:
            continue
        if ob.type in {"CURVES", "POINTCLOUD", "VOLUME", "GPENCIL", "GREASEPENCIL"}:
            # 形はあるが PMX に入れられない(または入れられなかった)もの。ライト・カメラと混ぜず、理由を分けて『確認してほしいこと』に出す
            r = pre_reason.get(ob.name)
            if r is not None and not opts.include_hidden:
                col.excluded.append({"object": ob.name, "reason": r})
            else:
                col.excluded.append({"object": ob.name, "reason": "hair_curves" if ob.type == "CURVES" else "unsupported_type",
                                     "type": ob.type})
            continue
        if ob.type in {"LIGHT", "CAMERA", "SPEAKER", "LIGHT_PROBE", "ARMATURE", "LATTICE"}:
            col.excluded.append({"object": ob.name, "reason": "not_geometry"})
            if ob.type == "LIGHT":
                col.stats["lights"] += 1
            elif ob.type == "CAMERA":
                col.stats["cameras"] += 1
            continue
        if ob.type == "EMPTY":
            if ob.instance_type == "COLLECTION" and ob.instance_collection is not None and not opts.include_hidden:
                r = pre_reason.get(ob.name)
                if r is not None:
                    e = {"object": ob.name, "reason": r}
                    if ob.name in sources:
                        e["used_as_instance_source"] = True
                    col.excluded.append(e)
            continue
        if ob.type in GEOM_TYPES:
            r = pre_reason.get(ob.name)
            if r is not None and not opts.include_hidden:
                if ob.name in col.skipped_sources:
                    r = col.skipped_sources[ob.name]   # コレクションインスタンスの中身として、レンダー無効・カメラから見えない設定のため除いた
                e = {"object": ob.name, "reason": r}
                if ob.name in sources:
                    e["used_as_instance_source"] = True   # 複製の元として使われている（複製された形ではPMXに入っている）
                col.excluded.append(e)
                listed.add(ob.name)
            elif r is None and ob.name in col.stats["no_faces"]:
                col.excluded.append({"object": ob.name, "reason": "not_geometry"})
    # コレクションインスタンスの中身だけにあって、シーンには直接置かれていないレンダー無効のオブジェクト
    for name, why in col.skipped_sources.items():
        if name not in listed and name not in seen_owners:
            col.excluded.append({"object": name, "reason": why})
    # 複製の発生元で、本体だけ入れなかったもの(複製した形は入っている)
    for name, why in col.hidden_bodies.items():
        col.excluded.append({"object": name, "reason": why, "instances_included": name in seen_owners})
    # ボリューム(霧・光線)だけの物
    for name in col.volume_only:
        if name not in seen_owners:
            col.excluded.append({"object": name, "reason": "volume_only"})

    # 「画面」と「レンダー」で設定が違うモディファイア(PMX は『画面』の設定で作る。気づかないと形が違う)
    for owner in sorted(seen_owners):
        ob = bpy.data.objects.get(owner)
        if ob is None:
            continue
        diffs = []
        for mod in getattr(ob, "modifiers", []):
            try:
                if mod.show_viewport != mod.show_render:
                    diffs.append(T('%s (%s) is %s') % (mod.name, mod.type, T('off in the viewport, on in render') if mod.show_render else T('on in the viewport, off in render')))
                elif mod.type in ("SUBSURF", "MULTIRES") and mod.show_viewport and int(mod.levels) != int(mod.render_levels):
                    diffs.append(T('%s (%s): %d in the viewport, %d in render') % (mod.name, mod.type, int(mod.levels), int(mod.render_levels)))
            except Exception:  # noqa: BLE001
                pass
        if diffs:
            col.view_render_diff[owner] = diffs
    return col
