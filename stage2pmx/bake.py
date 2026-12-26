# -*- coding: utf-8 -*-
"""
bake.py
-------
画像1枚で表せない材質（模様を計算で作っている・頂点カラー・複数画像の合成・ノードグループなど）を、
Cycles で「照明なしの色」の画像にする。透明度が絡めばアルファも別に焼いて RGBA の PNG にする。

作業は使い捨てのメッシュ(geom.bake_mesh)と使い捨てのヘルパーオブジェクトの上で行い、
元のオブジェクトにも材質のノードにも痕跡を残さない（作った一時ノードは必ず元に戻す）。
色の焼き方: 材質の表面を一時的に「放射(Emission)」に差し替え、その色に Base Color(または Color)の元を繋いで
EMIT をベイクする。Principled の金属度などで暗くならず、「色そのもの」が取れる。
"""

import contextlib
import math
import traceback

import bpy
import numpy as np

from . import materials as M
from .i18n import T

TARGET_NODE = "s2p_bake_target"
BAKE_UV_NAME = "S2P_bake"

# 色(EMIT)のベイクは、照明の計算が無い決まった値を書くだけなので、サンプル数は縁の滑らかさにしか効かない。
# 16 → 4 にしても見た目はほぼ同じで、1回の時間が約1/4になる（光と影を焼く実験的オプションだけ 64）。
BAKE_SAMPLES_EMIT = 4
BAKE_SAMPLES_LIGHTING = 64
# 時間が掛かり過ぎるシーン（ベイク対象が数千など）で、残りを単色にして先へ進む上限(秒)。環境変数 S2P_BAKE_BUDGET_SEC で変えられる。
BAKE_BUDGET_SEC = 600.0
_BUDGET_MESSAGE_EN = 'Skipped because the time limit for baking was exceeded'
# ベイク先の画像の初期色。ベイクが動けば全部上書きされるので、この色のまま残っていたら「何も書き込まれなかった」と分かる
# (8bit の画像で正確に表せる値。灰色などの実在しうる色にしないことで、本物のベイク結果と取り違えない)
SENTINEL_RGB = (128.0 / 255.0, 64.0 / 255.0, 192.0 / 255.0)
_NOT_WRITTEN_MESSAGE_EN = ('Baking ran, but nothing was written to the image '
                           '(for example, the material cannot be edited or the bake target node cannot be selected)')


def __getattr__(name):
    # BUDGET_MESSAGE / NOT_WRITTEN_MESSAGE は、言語が決まった後の、参照した時点の言語で返す(読み込み時に訳を固定しない)
    if name == "BUDGET_MESSAGE":
        return T(_BUDGET_MESSAGE_EN)
    if name == "NOT_WRITTEN_MESSAGE":
        return T(_NOT_WRITTEN_MESSAGE_EN)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


@contextlib.contextmanager
def isolated_scene(context):
    """ベイクの間だけ、シーンのほかのオブジェクトを描画の対象から外す。

    Cycles はベイクのたびにシーン全体を読み込むため、オブジェクトが何千もあると1回ごとに何秒も掛かる。
    ベイクには使い捨てのヘルパーだけがあればよい（材質は UV・頂点カラー・生成座標だけで決まる）ので、
    第1階層のコレクションを除外し、シーン直下のオブジェクトはレンダー無効にして、終わったら元に戻す。
    """
    vl = context.view_layer
    scene = context.scene
    saved_lc = []
    saved_obj = []
    try:
        for lc in vl.layer_collection.children:
            if not lc.exclude:
                saved_lc.append(lc)
                lc.exclude = True
        for ob in scene.collection.objects:
            if not ob.hide_render:
                saved_obj.append(ob)
                ob.hide_render = True
        yield
    finally:
        for ob in saved_obj:
            try:
                ob.hide_render = False
            except Exception:  # noqa: BLE001
                pass
        for lc in saved_lc:
            try:
                lc.exclude = False
            except Exception:  # noqa: BLE001
                pass


class BakeResult:
    def __init__(self):
        self.ok = False
        self.rel = None
        self.abs_path = None
        self.uv_name = None
        self.uv_created = False
        self.has_alpha = False
        self.message = ""
        self.size = 0                # 実際に焼いた画像の一辺(px)
        self.base_size = 0           # 設定の bake_size
        self.extent_m = 0.0          # この材質の面が占める大きさ(ワールド座標で一番長い辺、m)


class _Target:
    def __init__(self, mat, info, src_name=None):
        self.mat = mat                      # ベイクで一時的にノードを改造する材質(リンクした材質のときは、使い捨ての複製)
        self.src_name = src_name or mat.name   # 元の材質の名前(ファイル名・レポート用)
        self.info = info
        self.slots = []
        self.node = None
        self.img_c = None
        self.img_a = None
        self.want_alpha = False
        self.color_hook = None
        self.alpha_hook = None
        self.size = 0
        self.extent_m = 0.0


# ---------------------------------------------------------------------------
# UV
# ---------------------------------------------------------------------------

def _uv_slot_ok(geom, uv_name, slot):
    """その UV のまま焼いて問題ないか（0..1 に収まり、極端に重なっていない）。"""
    uv = geom.uv.get(uv_name)
    if uv is None:
        return False
    sel = np.nonzero(geom.tri_mat == slot)[0]
    if len(sel) == 0:
        return False
    pts = uv[geom.tri_loops[sel]]          # (m,3,2)
    if pts.min() < -1e-3 or pts.max() > 1.0 + 1e-3:
        return False
    a = pts[:, 1] - pts[:, 0]
    b = pts[:, 2] - pts[:, 0]
    area = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()
    return 1e-7 < area <= 1.05


def _smart_project(**kw):
    try:
        bpy.ops.uv.smart_project(**kw)
    except TypeError:
        kw.pop("scale_to_bounds", None)
        kw.pop("correct_aspect", None)
        bpy.ops.uv.smart_project(**kw)


def _read_uv(me, layer):
    n = len(me.loops)
    arr = np.empty(n * 2, dtype=np.float32)
    try:
        layer.uv.foreach_get("vector", arr)
    except Exception:  # noqa: BLE001
        layer.data.foreach_get("uv", arr)
    return arr.reshape(n, 2)


def _choose_uv(context, ob, me, geom, targets):
    """ベイクに使う UV を決める。戻り値 (uv名, 作り直したか)。"""
    slots = [s for t in targets for s in t.slots]
    default = geom.uv_default
    if default is not None and all(_uv_slot_ok(geom, default, s) for s in slots):
        me.uv_layers.active = me.uv_layers[default]
        return default, False

    layer = me.uv_layers.get(BAKE_UV_NAME)
    if layer is None:
        if len(me.uv_layers) >= 8:
            # UV は最大8枚。ベイク用メッシュは使い捨て（出力の UV は geom.uv の配列から取る）なので、既定以外を1枚外す
            for l in list(me.uv_layers)[::-1]:
                if l.name != default:
                    me.uv_layers.remove(l)
                    break
        layer = me.uv_layers.new(name=BAKE_UV_NAME, do_init=False)
        if layer is None:
            raise RuntimeError(T('Could not create the UV map for baking'))
    me.uv_layers.active = layer
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for t in targets:
            bpy.ops.mesh.select_all(action="DESELECT")
            for s in t.slots:
                ob.active_material_index = s
                bpy.ops.object.material_slot_select()
            _smart_project(angle_limit=math.radians(66.0), island_margin=0.004, area_weight=0.0,
                           correct_aspect=True, scale_to_bounds=False)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    arr = _read_uv(me, me.uv_layers[BAKE_UV_NAME])
    if len(arr) != len(geom.loop_vert):
        raise RuntimeError(T('The corner count of the bake mesh does not match the original'))
    geom.uv[BAKE_UV_NAME] = arr
    return BAKE_UV_NAME, True


# ---------------------------------------------------------------------------
# ノードの一時改造
# ---------------------------------------------------------------------------

class _Hook:
    """材質の表面を Emission に差し替えた記録。unhook() で元に戻す。"""

    def __init__(self, mat):
        self.mat = mat
        self.nt = mat.node_tree
        self.out = M.output_node(self.nt)
        self.orig_from = None
        self.nodes = []
        if self.out is not None and self.out.inputs["Surface"].is_linked:
            self.orig_from = self.out.inputs["Surface"].links[0].from_socket

    def set_color(self, socket, default_rgba, invert=False):
        nt = self.nt
        for n in self.nodes:
            try:
                nt.nodes.remove(n)
            except Exception:  # noqa: BLE001
                pass
        self.nodes = []
        em = nt.nodes.new("ShaderNodeEmission")
        em.name = "s2p_emit"
        self.nodes.append(em)
        if socket is not None:
            src = socket
            if invert:
                mn = nt.nodes.new("ShaderNodeMath")
                mn.name = "s2p_invert"
                mn.operation = "SUBTRACT"
                mn.use_clamp = True
                mn.inputs[0].default_value = 1.0
                nt.links.new(src, mn.inputs[1])
                self.nodes.append(mn)
                src = mn.outputs[0]
            nt.links.new(src, em.inputs["Color"])
        else:
            em.inputs["Color"].default_value = tuple(default_rgba)
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs[0], self.out.inputs["Surface"])

    def unhook(self):
        nt = self.nt
        for n in self.nodes:
            try:
                nt.nodes.remove(n)
            except Exception:  # noqa: BLE001
                pass
        self.nodes = []
        if self.out is not None and self.orig_from is not None:
            try:
                nt.links.new(self.orig_from, self.out.inputs["Surface"])
            except Exception:  # noqa: BLE001
                pass


def _target_node(mat):
    nt = mat.node_tree
    node = nt.nodes.get(TARGET_NODE)
    if node is None:
        node = nt.nodes.new("ShaderNodeTexImage")
        node.name = TARGET_NODE
        node.label = TARGET_NODE
    return node


def _activate(mat, node):
    nt = mat.node_tree
    for n in nt.nodes:
        n.select = False
    node.select = True
    nt.nodes.active = node


def _needs_local_copy(m):
    """別の .blend からリンクした材質は、ノードを一時的に改造できない(読み取り専用)ので、ベイクには使い捨ての複製を使う。"""
    if m is None:
        return False
    try:
        return getattr(m, "library", None) is not None or not bool(getattr(m, "is_editable", True))
    except Exception:  # noqa: BLE001
        return False


def _neutralize_metal(mat):
    """使い捨ての材質 mat の Principled の Metallic と Transmission を 0 にする(ノードグループの中も。グループは複製して差し替える)。
    Diffuse の色パスで焼くとき、金属・透過の分だけ色が暗くなる(金属度 0.8 なら 2割に)のを防ぐ。戻り値: 作った複製のグループ(あとで消す)"""
    made = []
    seen = {}

    def fix(nt, depth):
        for n in list(nt.nodes):
            bl = n.bl_idname
            if bl == "ShaderNodeBsdfPrincipled":
                for nm in ("Metallic", "Transmission Weight", "Transmission"):
                    sock = n.inputs.get(nm)
                    if sock is None:
                        continue
                    for lk in list(sock.links):
                        nt.links.remove(lk)
                    sock.default_value = 0.0
            elif bl == "ShaderNodeGroup" and getattr(n, "node_tree", None) is not None and depth < 4:
                key = n.node_tree.as_pointer()
                g = seen.get(key)
                if g is None:
                    g = n.node_tree.copy()
                    seen[key] = g
                    made.append(g)
                    fix(g, depth + 1)
                n.node_tree = g

    if mat.node_tree is not None:
        fix(mat.node_tree, 0)
    return made


def _has_hair_info(mat):
    try:
        return any(n.bl_idname == "ShaderNodeHairInfo" for n in mat.node_tree.nodes)
    except Exception:  # noqa: BLE001
        return False


def _neutralize_hair_info(mat, hair):
    """使い捨ての材質 mat の Hair Info ノード(毛の根元からの位置・長さ・太さ)を、固定の値に差し替える。
    ヘアカーブをメッシュにした形の上では Hair Info は役に立たない(根元の値 0 になって暗くなる)。PMX は1枚の画像なので毛1本の中の変化は出せないため、
    根元から先までの真ん中(Intercept=0.5)の色にする。"""
    nt = mat.node_tree
    vals = {"Intercept": 0.5, "Is Strand": 1.0, "Random": 0.5,
            "Length": float((hair or {}).get("length") or 0.3), "Thickness": float((hair or {}).get("thickness") or 0.02)}
    for n in list(nt.nodes):
        if n.bl_idname != "ShaderNodeHairInfo":
            continue
        for sock in n.outputs:
            if sock.name not in vals or not sock.links:
                continue
            vn = nt.nodes.new("ShaderNodeValue")
            vn.outputs[0].default_value = vals[sock.name]
            for lk in list(sock.links):
                to = lk.to_socket
                nt.links.remove(lk)
                nt.links.new(vn.outputs[0], to)


def _make_dummy_material():
    m = bpy.data.materials.new("s2p_dummy_material")
    try:
        setattr(m, "use_nodes", True)   # 4.2 では必要。5.0 以降は常にノード、6.0 で属性ごと削除予定
    except Exception:  # noqa: BLE001
        pass
    return m


# ---------------------------------------------------------------------------
# ベイク本体
# ---------------------------------------------------------------------------

def _setup_cycles(scene, samples):
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    try:
        cy.device = "CPU"
    except Exception:  # noqa: BLE001
        pass
    for name, val in (("samples", samples), ("use_denoising", False), ("use_adaptive_sampling", False)):
        try:
            setattr(cy, name, val)
        except Exception:  # noqa: BLE001
            pass
    try:
        scene.render.bake.margin_type = "EXTEND"
    except Exception:  # noqa: BLE001
        pass


def _run_bake(btype, margin_px, pass_filter=None):
    # use_clear=False: 画像は最初に『初期色(SENTINEL_RGB)』で塗ってあり、焼かれなかった所はその色のまま残る。
    # (True だと焼かれなかった所が真っ黒になり、本物の黒と見分けがつかない。見分けられないと、面が極端に細かいとき
    #  拾った色に黒い点が混ざる)
    kwargs = dict(type=btype, margin=int(margin_px), use_clear=False)
    if pass_filter:
        kwargs["pass_filter"] = pass_filter
    try:
        bpy.ops.object.bake(margin_type="EXTEND", **kwargs)
    except TypeError:
        bpy.ops.object.bake(**kwargs)


def _target_extent_m(geom, slots):
    """その材質の面が占める大きさ(ワールド座標の箱の一番長い辺、m)。インスタンスは最初の置き場所で測る。"""
    try:
        sel = np.isin(geom.tri_mat, np.asarray(list(slots), dtype=geom.tri_mat.dtype))
        if not sel.any():
            return 0.0
        vidx = np.unique(geom.loop_vert[geom.tri_loops[sel].ravel()])
        co = geom.co[vidx].astype(np.float64)
        fm = getattr(geom, "first_matrix", None)
        if fm is not None:
            m4 = np.array([list(map(float, r)) for r in fm], dtype=np.float64)
            co = co @ m4[:3, :3].T + m4[:3, 3]
        ext = co.max(axis=0) - co.min(axis=0)
        return float(ext.max())
    except Exception:  # noqa: BLE001
        return 0.0


def _auto_bake_size(base, extent_m, detail_cm):
    """大きい物ほど画像を大きくする(2倍ずつ、上限 MAX_BAKE_SIZE)。1px が detail_cm 以下になる最小の大きさ。detail_cm<=0 なら base のまま。"""
    from .options import MAX_BAKE_SIZE
    size = int(base)
    if detail_cm <= 0 or extent_m <= 0:
        return size
    need = extent_m * 100.0 / detail_cm
    while size < need and size < MAX_BAKE_SIZE:
        size *= 2
    return min(size, MAX_BAKE_SIZE)


def bake_geometry(context, geom, targets, opts, exporter, notes):
    """geom の COMPLEX 材質をまとめてベイクする。
    targets: [(slot, MatInfo)]。戻り値: {slot: BakeResult}"""
    results = {slot: BakeResult() for slot, _ in targets}
    me = getattr(geom, "bake_mesh", None)
    if me is None:
        for r in results.values():
            r.message = T('Could not prepare the mesh for baking')
        return results

    # 材質ごとにまとめる（同じ材質が複数スロットにあっても1枚）
    tg = {}
    for slot, inf in targets:
        key = inf.mat.as_pointer()
        t = tg.get(key)
        if t is None:
            t = _Target(inf.mat, inf)
            tg[key] = t
        t.slots.append(slot)
    tlist = list(tg.values())

    # 使い捨ての複製に差し替えてベイクする材質(元の材質には何もしない):
    #   ・別の .blend からリンクした材質(読み取り専用で、ノードを一時的に改造できない)
    #   ・Diffuse の色パスで焼くことになり、金属・透過を使っている材質(Metallic・Transmission を 0 にして、色が暗くならないようにする)
    local_copies = {}
    extra_groups = []     # 複製したノードグループ(あとで消す)
    # EMIT(色の入力につないで焼く)ができない材質が1つでもあると、同じ形の材質は全部 Diffuse の色パスで焼く(下の「色のベイク」と同じ判定)
    diffuse_path = False
    if not opts.bake_lighting:
        for t in tlist:
            try:
                if M.output_node(t.mat.node_tree) is None or M.color_input_of(t.mat) is None:
                    diffuse_path = True
                    break
            except Exception:  # noqa: BLE001
                diffuse_path = True
                break
    hair = getattr(geom, "hair", None)
    for t in tlist:
        orig = t.mat
        neutral = diffuse_path and bool(getattr(t.info, "dims_diffuse", False))
        hair_mat = hair is not None and _has_hair_info(orig)
        if _needs_local_copy(orig) or neutral or hair_mat:
            c = orig.copy()
            c.name = "s2p_bakecopy_" + orig.name[:40]
            local_copies[orig.as_pointer()] = c
            if neutral:
                extra_groups.extend(_neutralize_metal(c))
            if hair_mat:
                _neutralize_hair_info(c, hair)
            t.mat = c
            t.info = M.classify(c)
            t.src_name = orig.name

    def local_of(m):
        c = local_copies.get(m.as_pointer())
        if c is None and _needs_local_copy(m):
            c = m.copy()                 # ベイクの対象ではない、リンクした材質のスロットも、ベイク先ノードを置けるよう複製にする
            c.name = "s2p_bakecopy_" + m.name[:40]
            local_copies[m.as_pointer()] = c
        return c if c is not None else m

    scene = context.scene
    vl = context.view_layer
    prev_engine = scene.render.engine
    # 選択状態は『名前』で控える。ベイクの最後に使い捨てのヘルパーを消すので、Object への参照を持ち越すと
    # (特に Blender 4.2 では)解放済みのものを読んでクラッシュすることがある
    prev_active_obj = vl.objects.active
    prev_active = prev_active_obj.name if prev_active_obj is not None else None
    prev_selected = [o.name for o in vl.objects if o.select_get()]
    del prev_active_obj
    ob = None
    dummy_mat = None
    dummy_img = None
    temp_images = []
    used_mats = []
    try:
        base_size = int(opts.bake_size)
        detail_cm = float(getattr(opts, "bake_detail_cm", 0.0) or 0.0)

        # ---- 材質スロットを整える（空きスロットにはダミー材質）----
        # materials.clear() は全ての面の material_index を 0 に戻してしまう(Blender の仕様)ので、先に控えておいて戻す。
        # 戻さないと、スロット1以降の材質の面が全部スロット0扱いになり、ベイク画像が真っ黒になる。
        saved_idx = np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get("material_index", saved_idx)
        me.materials.clear()
        slot_mats = list(geom.slots) or [None]
        for m in slot_mats:
            if m is None:
                if dummy_mat is None:
                    dummy_mat = _make_dummy_material()
                me.materials.append(dummy_mat)
            else:
                me.materials.append(local_of(m))
        if len(saved_idx):
            me.polygons.foreach_set("material_index", np.clip(saved_idx, 0, len(slot_mats) - 1).astype(np.int32))
            me.update()

        # ---- ヘルパーオブジェクト ----
        ob = bpy.data.objects.new("s2p_bake_helper", me)
        scene.collection.objects.link(ob)
        fm = getattr(geom, "first_matrix", None)
        if fm is not None:
            from mathutils import Matrix
            ob.matrix_world = Matrix([list(map(float, r)) for r in fm])
        vl.update()
        for nm in prev_selected:
            o = bpy.data.objects.get(nm)
            if o is not None:
                try:
                    o.select_set(False)
                except Exception:  # noqa: BLE001
                    pass
        ob.select_set(True)
        vl.objects.active = ob

        # ---- UV ----
        uv_name, uv_created = _choose_uv(context, ob, me, geom, tlist)
        # 画像の大きさ: 大きいオブジェクト(広い床・長い壁)ほど大きくする(1px ≈ detail_cm が目安)。小さい物は設定値のまま
        for t in tlist:
            t.extent_m = _target_extent_m(geom, t.slots)
            t.size = _auto_bake_size(base_size, t.extent_m, detail_cm)
        # メモリの歯止め: 1つの形で同時に作る画像の合計を 4096² の 2 枚分までにする(超えたら大きいものから半分に。設定値より小さくはしない)
        from .options import MAX_BAKE_SIZE
        pixel_budget = 2 * MAX_BAKE_SIZE * MAX_BAKE_SIZE
        while sum(t.size * t.size for t in tlist) > pixel_budget:
            big = max(tlist, key=lambda t: t.size)
            if big.size <= base_size:
                break
            big.size //= 2

        # ---- ターゲット画像 ----
        for t in tlist:
            inf = t.info
            t.want_alpha = inf.needs_alpha_bake
            stem = "%s_%s_baked" % (geom.name, t.src_name)
            t.img_c = bpy.data.images.new("s2p_" + stem[:40], t.size, t.size, alpha=t.want_alpha)
            temp_images.append(t.img_c)
            try:
                t.img_c.generated_color = (SENTINEL_RGB[0], SENTINEL_RGB[1], SENTINEL_RGB[2], 1.0)
            except Exception:  # noqa: BLE001
                pass
            if t.want_alpha:
                t.img_a = bpy.data.images.new("s2p_a_" + stem[:38], t.size, t.size, alpha=False)
                t.img_a.colorspace_settings.name = "Non-Color"
                temp_images.append(t.img_a)
        dummy_img = bpy.data.images.new("s2p_dummy_img", 8, 8)
        temp_images.append(dummy_img)

        # 全スロットの材質に「ベイク先」ノードを用意（無いとエラーになるため、ダミー画像を入れる）
        for m in me.materials:
            if m is None or m in used_mats:
                continue
            used_mats.append(m)
            node = _target_node(m)
            node.image = dummy_img
            _activate(m, node)

        _setup_cycles(scene, BAKE_SAMPLES_EMIT if not opts.bake_lighting else BAKE_SAMPLES_LIGHTING)
        margin = max(4, max(t.size for t in tlist) // 128)

        # ---- 色のベイク ----
        use_lighting = bool(opts.bake_lighting)
        for t in tlist:
            t.node = _target_node(t.mat)
            t.node.image = t.img_c
            _activate(t.mat, t.node)
            if use_lighting:
                continue
            ci = M.color_input_of(t.mat)
            t.color_hook = _Hook(t.mat)
            if t.color_hook.out is None:
                t.color_hook = None
                continue
            if ci is not None:
                r = M._resolve_link(ci)
                if r is not None:
                    t.color_hook.set_color(r[1], None)
                else:
                    t.color_hook.set_color(None, tuple(ci.default_value))
        use_emit = (not use_lighting) and all(t.color_hook is not None and t.color_hook.nodes for t in tlist)
        if use_lighting:
            _run_bake("COMBINED", margin)
        elif use_emit:
            _run_bake("EMIT", margin)
        else:
            # 一部の材質は色の元を特定できない（ノードグループ・Mix Shader 等）→ Diffuse の色パスで焼く
            for t in tlist:
                if t.color_hook is not None:
                    t.color_hook.unhook()
                    t.color_hook = None
            _run_bake("DIFFUSE", margin, pass_filter={"COLOR"})
        for t in tlist:
            if t.color_hook is not None:
                t.color_hook.unhook()
                t.color_hook = None

        # ---- アルファのベイク ----
        alpha_targets = [t for t in tlist if t.want_alpha]
        if alpha_targets:
            for t in tlist:
                t.node.image = t.img_a if t.want_alpha else dummy_img
                _activate(t.mat, t.node)
            for t in alpha_targets:
                spec = t.info.alpha_bake
                sock = None
                invert = False
                if spec["kind"] == "IMAGE" and spec["node"] is not None:
                    sock = spec["node"].outputs.get("Alpha")
                else:
                    sock = spec["socket"]
                    invert = bool(spec["invert"])
                t.alpha_hook = _Hook(t.mat)
                t.alpha_hook.set_color(sock, (1.0, 1.0, 1.0, 1.0), invert=invert)
            # アルファを取らない材質も、焼き先がダミー画像なので壊れない
            _run_bake("EMIT", margin)
            for t in alpha_targets:
                t.alpha_hook.unhook()
                t.alpha_hook = None

        # ---- 合成して保存 ----
        for t in tlist:
            has_alpha = False
            buf_c = np.empty(t.size * t.size * 4, dtype=np.float32)
            t.img_c.pixels.foreach_get(buf_c)
            if t.want_alpha and t.img_a is not None:
                buf_a = np.empty(t.size * t.size * 4, dtype=np.float32)
                t.img_a.pixels.foreach_get(buf_a)
                buf_c[3::4] = buf_a[0::4]
                del buf_a
                t.img_c.pixels.foreach_set(buf_c)
                t.img_c.alpha_mode = "STRAIGHT"
                has_alpha = True
            # 事後チェック: 焼けた所(初期色 SENTINEL_RGB のままではない所)の色が全部 0(真っ黒)なら、ベイクが正しく動かなかったとみなして単色に落とす
            # (面を取り違えた・UV が空など。黙って真っ黒の面を MMD に渡さない)
            rgb = buf_c.reshape(-1, 4)[:, :3]
            # もう1つの事後チェック: 初期色のまま全面が残っていたら、ベイクは画像に何も書いていない。
            # (Blender は『ベイク先のノードが選べない』ときもエラーにせず終わるので、ここで見張る。黙って偽の画像を MMD に渡さない)
            is_sentinel = np.all(np.abs(rgb - np.array(SENTINEL_RGB, dtype=np.float32)) < 0.004, axis=1)
            n_sentinel = int(is_sentinel.sum())
            untouched = n_sentinel == len(is_sentinel)
            blank = (not untouched) and float(rgb[~is_sentinel].max()) <= 1e-6
            if (not blank) and (not untouched) and n_sentinel:
                # 焼かれなかった所(面が極端に細かいと、1つ1つの面が1ピクセルに満たず、塗られない所が残る)に初期色の紫が残らないよう、
                # 焼けた所の平均色で埋める(模様のある画像でも、UV の面の上は焼けているので、面の上の色は変わらない)
                rgb[is_sentinel] = rgb[~is_sentinel].mean(axis=0)
                t.img_c.pixels.foreach_set(buf_c)
            del buf_c, rgb, is_sentinel
            if blank or untouched:
                for s_ in t.slots:
                    results[s_].message = (T('The baked image was solid black (baking may not have worked correctly)') if blank else T(_NOT_WRITTEN_MESSAGE_EN))
                continue
            rel, abs_path = exporter.reserve("%s_%s_baked" % (geom.name, t.src_name), ".png")
            exporter._ensure_dir()
            t.img_c.filepath_raw = abs_path
            t.img_c.file_format = "PNG"
            t.img_c.save()
            exporter.records.append({"file": rel, "source": T("(baked) material '%s'") % t.src_name, "kind": "baked"})
            for s in t.slots:
                r = results[s]
                r.ok = True
                r.rel = rel
                r.abs_path = abs_path
                r.uv_name = uv_name
                r.uv_created = uv_created
                r.has_alpha = has_alpha
                r.size = t.size
                r.base_size = base_size
                r.extent_m = t.extent_m
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        for r in results.values():
            if not r.ok:
                r.message = "%s: %s" % (type(exc).__name__, exc)
    finally:
        # 一時ノード・フックを必ず元に戻す
        for t in tlist:
            for h in (t.color_hook, t.alpha_hook):
                if h is not None:
                    try:
                        h.unhook()
                    except Exception:  # noqa: BLE001
                        pass
        for m in used_mats:
            try:
                n = m.node_tree.nodes.get(TARGET_NODE)
                if n is not None:
                    m.node_tree.nodes.remove(n)
            except Exception:  # noqa: BLE001
                pass
        try:
            if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:  # noqa: BLE001
            pass
        if ob is not None:
            try:
                ob.select_set(False)
                vl.objects.active = None
            except Exception:  # noqa: BLE001
                pass
            try:
                bpy.data.objects.remove(ob, do_unlink=True)
            except Exception:  # noqa: BLE001
                pass
            ob = None
            try:
                vl.update()       # 消したヘルパーをビューレイヤーの一覧から確実に外す(しないと、次に vl.objects を回したとき 4.2 が落ちる)
            except Exception:  # noqa: BLE001
                pass
        for img in temp_images:
            try:
                bpy.data.images.remove(img)
            except Exception:  # noqa: BLE001
                pass
        if dummy_mat is not None:
            try:
                bpy.data.materials.remove(dummy_mat)
            except Exception:  # noqa: BLE001
                pass
        for c in local_copies.values():
            try:
                bpy.data.materials.remove(c)
            except Exception:  # noqa: BLE001
                pass
        for g in extra_groups:
            try:
                bpy.data.node_groups.remove(g)
            except Exception:  # noqa: BLE001
                pass
        try:
            bpy.data.meshes.remove(me)
        except Exception:  # noqa: BLE001
            pass
        geom.bake_mesh = None
        scene.render.engine = prev_engine
        try:
            # ビューレイヤーの一覧(vl.objects)は回さない。控えておいた名前から引いて元に戻す
            for nm in prev_selected:
                o = bpy.data.objects.get(nm)
                if o is not None and nm in vl.objects:
                    o.select_set(True)
            act = bpy.data.objects.get(prev_active) if prev_active else None
            vl.objects.active = act if (act is not None and act.name in vl.objects) else None
        except Exception:  # noqa: BLE001
            pass
    return results
