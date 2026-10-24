# -*- coding: utf-8 -*-
"""
verify_theater.py -- theater.blend と manifest.json が一致しているかを、開き直した .blend だけから独立に確かめる。
  <Blender> -b --factory-startup <出力フォルダ>/theater.blend -P verify_theater.py -- <出力フォルダ> [結果JSONの保存先]

確認すること
  1. 開いたシーン / ビューレイヤー / フレーム
  2. オブジェクト名・種類の過不足
  3. should_export (.blend のフラグだけから別実装で判定し直す)
  4. world_bbox_center / size と頂点数 (評価済みメッシュ new_from_object で測り直す)
  5. instances (GN / 配列 / Mirror / コレクションインスタンス / パーティクル)
  6. appearance (マテリアルのノードを読み直す。GN の Set Material・オブジェクト側スロット・Object Info の元も追う)
  7. 画像ファイル (textures/ に実在するか、packed 専用か、サイズ)
"""
import bpy, sys, os, json, math, struct, warnings
import numpy as np
from collections import defaultdict
from mathutils import Vector

warnings.filterwarnings("ignore", category=DeprecationWarning)
argv = sys.argv
args = argv[argv.index("--") + 1:] if "--" in argv else []
OUT = os.path.abspath(args[0])
RESULT = os.path.abspath(args[1]) if len(args) > 1 else None
man = json.load(open(os.path.join(OUT, "manifest.json"), encoding="utf-8"))
ROWS = {r["name"]: r for r in man["objects"]}

problems = []
checks = defaultdict(lambda: [0, 0])   # name -> [ok, ng]


def ok(kind, cond, msg=""):
    checks[kind][0 if cond else 1] += 1
    if not cond:
        problems.append("[%s] %s" % (kind, msg))


scene = bpy.context.scene
vl = bpy.context.view_layer
ok("scene", scene.name == man["active_scene"], "scene %s != %s" % (scene.name, man["active_scene"]))
ok("scene", vl.name == man["active_view_layer"], "view layer %s != %s" % (vl.name, man["active_view_layer"]))
ok("scene", scene.frame_current == man["frame_current"], "frame %d != %d" % (scene.frame_current, man["frame_current"]))
ok("scene", bpy.app.version_string == man["blender_version"], "version %s != %s" % (bpy.app.version_string, man["blender_version"]))
ok("scene", bpy.data.scenes[0].name != scene.name, "active scene is data.scenes[0] (not a trap)")
ok("scene", scene.view_layers[0].name != vl.name, "active view layer is view_layers[0] (not a trap)")

# ---------------------------------------------------------------- 2. 名前と種類
names_file = {o.name for o in bpy.data.objects}
ok("names", names_file == set(ROWS), "diff %r" % (names_file ^ set(ROWS)))
for o in bpy.data.objects:
    if o.name in ROWS:
        ok("types", ROWS[o.name]["type"] == o.type, "%s type %s != %s" % (o.name, o.type, ROWS[o.name]["type"]))


# ---------------------------------------------------------------- 3. should_export (別実装)
def included_in_layer(vl):
    """ビューレイヤーで除外されていないコレクションに入っているオブジェクト名の集合"""
    res = set()

    def rec(lc, inherited_excl):
        excl = inherited_excl or lc.exclude
        if not excl:
            for ob in lc.collection.objects:
                res.add(ob.name)
        for ch in lc.children:
            rec(ch, excl)

    rec(vl.layer_collection, False)
    return res


def eye_hidden_by_collection(vl):
    """レイヤーコレクションの目アイコン / コレクションのモニターアイコンで隠れているオブジェクト名"""
    res = set()

    def rec(lc, inherited):
        hid = inherited or lc.hide_viewport or lc.collection.hide_viewport
        if hid:
            for ob in lc.collection.objects:
                res.add(ob.name)
        for ch in lc.children:
            rec(ch, hid)

    rec(vl.layer_collection, False)
    return res


def render_disabled_by_collection(sc):
    """コレクションのカメラアイコンが切れた (祖先を含む) コレクションに入っているオブジェクトのうち、他の有効な経路が無いもの"""
    enabled = set()

    def rec(c, inherited_off):
        off = inherited_off or c.hide_render
        if not off:
            for ob in c.objects:
                enabled.add(ob.name)
        for ch in c.children:
            rec(ch, off)

    rec(sc.collection, False)
    return enabled


in_scene = {o.name for o in scene.objects}
in_layer = included_in_layer(vl)
coll_hidden = eye_hidden_by_collection(vl)
render_ok = render_disabled_by_collection(scene)


def expected_export(ob):
    if ob.type in ("LIGHT", "CAMERA"):
        return False
    if ob.name not in in_scene or ob.name not in in_layer:
        return False
    if ob.name in coll_hidden or ob.hide_viewport or ob.hide_get(view_layer=vl):
        return False
    if ob.hide_render or ob.name not in render_ok:
        return False
    if not ob.visible_camera or ob.is_holdout:
        return False
    if ob.type == "EMPTY":
        return ob.instance_type == "COLLECTION" and ob.instance_collection is not None and len(ob.instance_collection.all_objects) > 0
    if ob.particle_systems and any(p.settings.render_type != "NONE" for p in ob.particle_systems) and not ob.show_instancer_for_render:
        return False
    return True


for ob in bpy.data.objects:
    if ob.name in ROWS:
        ok("should_export", expected_export(ob) == ROWS[ob.name]["should_export"],
           "%s: file says %s, manifest says %s" % (ob.name, expected_export(ob), ROWS[ob.name]["should_export"]))


# ---------------------------------------------------------------- 4. bbox / 頂点数
def mesh_world(obj_eval, mat, dg):
    """(Nx3 world, n) 。CURVES は bound_box の 8 隅 + 制御点数"""
    if obj_eval.type == "CURVES":
        bb = [mat @ Vector(c) for c in obj_eval.bound_box]
        return np.array([[v.x, v.y, v.z] for v in bb], np.float64), len(obj_eval.data.points)
    try:
        me = bpy.data.meshes.new_from_object(obj_eval, preserve_all_data_layers=False, depsgraph=dg)
    except Exception:
        me = None
    if me is None:
        return None, 0
    n = len(me.vertices)
    if n == 0:
        bpy.data.meshes.remove(me)
        return None, 0
    a = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", a)
    a = a.reshape(n, 3).astype(np.float64)
    m = np.array(mat, np.float64)
    P = np.einsum("ij,nj->ni", m[:3, :3], a) + m[:3, 3]
    bpy.data.meshes.remove(me)
    return P, n


def measure_depsgraph():
    dg = bpy.context.evaluated_depsgraph_get()
    pts, cnt, inst = defaultdict(list), defaultdict(int), defaultdict(int)
    present = set()
    for di in dg.object_instances:
        o = di.object
        if di.is_instance:
            if di.parent is None:
                continue
            par = di.parent.original.name
            if di.particle_system is not None:
                inst[par + "#p"] += 1
                continue
            if o.type in ("LIGHT", "CAMERA", "EMPTY"):
                continue
            P, n = mesh_world(o, di.matrix_world, dg)
            inst[par] += 1
            if P is not None:
                pts[par].append(P)
                cnt[par] += n
        else:
            nm = o.original.name
            present.add(nm)
            if o.type in ("LIGHT", "CAMERA", "EMPTY"):
                pts[nm + "#loc"].append(np.array([list(o.matrix_world.translation)], np.float64))
                continue
            P, n = mesh_world(o, o.matrix_world, dg)
            if P is not None:
                pts[nm].append(P)
                cnt[nm] += n
            pts[nm + "#loc"].append(np.array([list(o.matrix_world.translation)], np.float64))
    res = {}
    for nm in present:
        if pts.get(nm):
            P = np.concatenate(pts[nm], 0)
            lo, hi = P.min(0), P.max(0)
        else:
            lo = hi = pts[nm + "#loc"][0][0]
        res[nm] = dict(c=(lo + hi) / 2, s=hi - lo, n=cnt.get(nm, 0), inst=inst.get(nm, 0))
    return res


def close(a, b, tol=2e-3):
    return all(abs(x - y) <= tol + 1e-4 * max(abs(x), abs(y)) for x, y in zip(a, b))


meas = measure_depsgraph()
# 評価に出てこないもの (除外・非表示・別シーン) は一時的に全部表示して測る (保存しない)
missing = [o for o in bpy.data.objects if o.name not in meas]


def unhide_all():
    def ex(lc):
        lc.exclude = False
        lc.hide_viewport = False
        for c in lc.children:
            ex(c)

    ex(vl.layer_collection)
    for o in bpy.data.objects:
        if o.name in scene.objects:
            o.hide_viewport = False
            o.hide_set(False, view_layer=vl)
    for c in bpy.data.collections:
        c.hide_viewport = False
    vl.update()


if missing:
    unhide_all()
    m2 = measure_depsgraph()
    for o in missing:
        if o.name in m2:
            meas[o.name] = m2[o.name]
alt = bpy.data.scenes[man["other_scenes"][0]]
alt_only = [o for o in bpy.data.objects if o.name not in meas and o.name in alt.objects]
if alt_only:
    win = bpy.context.window_manager.windows[0]
    win.scene = alt
    m3 = measure_depsgraph()
    for o in alt_only:
        if o.name in m3:
            meas[o.name] = m3[o.name]
    win.scene = scene

for name, r in ROWS.items():
    if name not in bpy.data.objects:
        continue
    ob = bpy.data.objects[name]
    if name in meas:
        m = meas[name]
        c, s, n = m["c"], m["s"], m["n"]
        evaluated = True
    else:
        mat = ob.matrix_basis if ob.parent is None else ob.matrix_world
        bb = [mat @ Vector(x) for x in ob.bound_box]
        P = np.array([[v.x, v.y, v.z] for v in bb])
        c, s, n = (P.min(0) + P.max(0)) / 2, P.max(0) - P.min(0), len(ob.data.vertices) if ob.type == "MESH" else 0
        evaluated = False
    ok("bbox_center", close(c, r["world_bbox_center"]), "%s center file=%s manifest=%s" % (name, np.round(c, 4).tolist(), r["world_bbox_center"]))
    ok("bbox_size", close(s, r["world_bbox_size"], 4e-3), "%s size file=%s manifest=%s" % (name, np.round(s, 4).tolist(), r["world_bbox_size"]))
    ok("vertex_count", abs(n - r["approx_vertex_count"]) <= max(2, 0.001 * n), "%s verts file=%d manifest=%d" % (name, n, r["approx_vertex_count"]))
    ok("evaluated_flag", evaluated == r["evaluated_in_depsgraph"], "%s evaluated %s vs %s" % (name, evaluated, r["evaluated_in_depsgraph"]))


# ---------------------------------------------------------------- 5. instances
def array_product(ob):
    k = 1
    for m in ob.modifiers:
        if m.type == "ARRAY":
            k *= m.count
        elif m.type == "MIRROR":
            k *= 2
    return k


def expected_instances(ob):
    if ob.type == "EMPTY" and ob.instance_type == "COLLECTION" and ob.instance_collection:
        return sum(array_product(o) for o in ob.instance_collection.all_objects if o.type == "MESH")
    if ob.type == "CURVES":
        return len(ob.data.curves)
    if ob.particle_systems:
        return ob.particle_systems[0].settings.count
    if any(m.type == "NODES" for m in ob.modifiers):
        n = meas.get(ob.name, {}).get("inst", 0)
        return n if n else 1
    return array_product(ob)


for name, r in ROWS.items():
    if name in bpy.data.objects:
        ob = bpy.data.objects[name]
        ok("instances", expected_instances(ob) == r["instances"], "%s instances file=%s manifest=%s" % (name, expected_instances(ob), r["instances"]))


# ---------------------------------------------------------------- 6. appearance
def lin2srgb(c):
    return [(1.055 * v ** (1 / 2.4) - 0.055) if v > 0.0031308 else 12.92 * v for v in c]


def mats_of(ob):
    """見た目に効くマテリアルを集める: スロット (OBJECT リンク優先) + GN の Set Material + Object Info の元"""
    out = []
    seen_obj = set()

    def add_obj(o):
        if o.name in seen_obj:
            return
        seen_obj.add(o.name)
        for sl in o.material_slots:
            if sl.material:
                out.append(sl.material)
        if o.type in ("CURVE", "FONT", "CURVES", "SURFACE", "META") and o.data and hasattr(o.data, "materials"):
            for m in o.data.materials:
                if m and m not in out:
                    out.append(m)
        for md in o.modifiers:
            if md.type == "NODES" and md.node_group:
                for n in md.node_group.nodes:
                    if n.bl_idname == "GeometryNodeSetMaterial":
                        mm = n.inputs["Material"].default_value
                        if mm:
                            out.append(mm)
                    if n.bl_idname == "GeometryNodeObjectInfo":
                        oo = n.inputs["Object"].default_value
                        if oo:
                            add_obj(oo)
        if o.type == "EMPTY" and o.instance_collection:
            for oo in o.instance_collection.all_objects:
                add_obj(oo)

    add_obj(ob)
    return out


def tex_nodes(m):
    return [n for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeTexImage" and n.image]


def img_file(img):
    return os.path.basename(bpy.path.abspath(img.filepath)) if img.filepath else img.name


def check_appearance(name, r):
    ob = bpy.data.objects[name]
    ap = r["appearance"]
    t = ap["type"]
    ms = mats_of(ob)
    if t == "none":
        return True, ""
    if not ms:
        return False, "no material found"
    if t in ("image", "alpha_image"):
        files = {img_file(n.image) for m in ms for n in tex_nodes(m)}
        names = {n.image.name for m in ms for n in tex_nodes(m)}
        if ap["image"] not in files and ap["image"] not in names:
            return False, "image %s not among %s" % (ap["image"], sorted(files | names))
        if t == "alpha_image":
            has_alpha = any(l.from_socket.name == "Alpha" and l.to_socket.name == "Alpha" for m in ms for l in m.node_tree.links)
            if not has_alpha:
                return False, "no Alpha link"
        return True, ""
    # 画像以外: スロット側の見た目に効くマテリアルのうち最初に一致するものがあればよい
    for m in ms:
        nodes = m.node_tree.nodes
        bs = [n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"]
        if t == "color" and bs and not tex_nodes(m):
            col = lin2srgb(list(bs[0].inputs["Base Color"].default_value)[:3])
            if all(abs(a - b) < 0.012 for a, b in zip(col, ap["rgb"])):
                return True, ""
        if t == "emission":
            em = [n for n in nodes if n.bl_idname == "ShaderNodeEmission"]
            if em:
                col = lin2srgb(list(em[0].inputs["Color"].default_value)[:3])
                if all(abs(a - b) < 0.012 for a, b in zip(col, ap["rgb"])):
                    return True, ""
            if bs and bs[0].inputs["Emission Strength"].default_value > 0:
                col = lin2srgb(list(bs[0].inputs["Emission Color"].default_value)[:3])
                if all(abs(a - b) < 0.012 for a, b in zip(col, ap["rgb"])):
                    return True, ""
        if t == "transparent" and bs:
            if abs(bs[0].inputs["Alpha"].default_value - ap["alpha"]) < 1e-3:
                col = lin2srgb(list(bs[0].inputs["Base Color"].default_value)[:3])
                if all(abs(a - b) < 0.012 for a, b in zip(col, ap["rgb"])):
                    return True, ""
        if t == "procedural" and not tex_nodes(m):
            ramps = [n for n in nodes if n.bl_idname == "ShaderNodeValToRGB"]
            if ramps:
                els = ramps[0].color_ramp.elements
                avg = [sum(lin2srgb(list(e.color)[:3])[k] for e in els) / len(els) for k in range(3)]
                if all(abs(a - b) < 0.02 for a, b in zip(avg, ap["dominant_rgb"])):
                    return True, ""
    return False, "no material matches %s %s (materials: %s)" % (t, ap, [m.name for m in ms])


for name, r in ROWS.items():
    if name in bpy.data.objects:
        good, why = check_appearance(name, r)
        ok("appearance", good, "%s: %s" % (name, why))

# ---------------------------------------------------------------- 7. 画像ファイル
def png_size(path):
    with open(path, "rb") as f:
        h = f.read(24)
    return struct.unpack(">II", h[16:24])


refs = {r["appearance"]["image"] for r in ROWS.values() if r["appearance"]["type"] in ("image", "alpha_image")}
for fn in sorted(refs):
    p = os.path.join(OUT, "textures", fn)
    if fn == "emblem_packed.png":
        img = bpy.data.images.get(fn)
        ok("images", img is not None and img.packed_file is not None and not os.path.exists(p), "%s must be packed-only" % fn)
    else:
        ok("images", os.path.exists(p), "missing texture file %s" % fn)
        if os.path.exists(p) and fn == "backdrop_sky_4096.png":
            ok("images", png_size(p)[0] == 4096, "backdrop width %s" % (png_size(p),))

# ---------------------------------------------------------------- まとめ
total_ok = sum(v[0] for v in checks.values())
total_ng = sum(v[1] for v in checks.values())
rows = list(ROWS.values())
summary = dict(
    blender=bpy.app.version_string, scene=scene.name, view_layer=vl.name,
    objects=len(rows), should_export_true=sum(1 for r in rows if r["should_export"]),
    checks={k: {"ok": v[0], "ng": v[1]} for k, v in checks.items()}, total_ok=total_ok, total_ng=total_ng,
    problems=problems[:60])
print("VERIFY SUMMARY " + json.dumps(summary, ensure_ascii=False))
if RESULT:
    with open(RESULT, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
for p in problems[:60]:
    print("PROBLEM", p)
