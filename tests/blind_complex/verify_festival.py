# -*- coding: utf-8 -*-
"""verify_festival.py -- re-opens <folder>/festival.blend in THIS Blender version and checks it against <folder>/manifest.json
   (names, types, should_export, evaluated world bbox centre/size, vertex counts, instance counts, opened scene/view layer/frame,
   and feature counts such as objects / materials / images / hierarchy depth / constraints / drivers / modifiers).

   <Blender> -b --factory-startup -P verify_festival.py -- <folder> [path to make_festival.py]
"""
import bpy, os, sys, json, math, collections
from mathutils import Vector, Matrix

args = sys.argv[sys.argv.index('--') + 1:]
folder = os.path.abspath(args[0])
here = os.path.dirname(os.path.abspath(__file__))
maker = args[1] if len(args) > 1 else os.path.join(here, 'make_festival.py')

# the measurement code is shared with the generator (between the MEASURE markers) so both sides measure the same way
src = open(maker, encoding='utf-8').read()
a = src.index('# ==== MEASURE-BEGIN')
b = src.index('# ==== MEASURE-END')
exec(compile('import bpy, math\nfrom mathutils import Vector\n' + src[a:b], 'measure_section', 'exec'), globals())

bpy.ops.wm.open_mainfile(filepath=os.path.join(folder, 'festival.blend'))
man = json.load(open(os.path.join(folder, 'manifest.json'), encoding='utf-8'))
fails, warns = [], []


def check(cond, msg):
    if not cond:
        fails.append(msg)
    return cond


scn = bpy.context.scene
vl = bpy.context.view_layer
check(scn.name == man['active_scene'], 'active scene %s != %s' % (scn.name, man['active_scene']))
check(vl.name == man['active_view_layer'], 'active view layer %s != %s' % (vl.name, man['active_view_layer']))
check(scn.frame_current == man['frame_current'], 'frame %s != %s' % (scn.frame_current, man['frame_current']))
print('OPENED: scene=%s view_layer=%s frame=%d blender=%s (manifest generated with %s)' % (scn.name, vl.name, scn.frame_current, bpy.app.version_string, man['blender_version']))

# ---- measure (evaluated)
meas = measure_objects(scn, vl)
for sc in bpy.data.scenes:
    if sc != scn:
        for k, v in measure_objects(sc, sc.view_layers[0]).items():
            meas.setdefault(k, v)
w = bpy.context.window_manager.windows[0]
w.scene = scn
w.view_layer = vl
meas.update(measure_orphans(set(meas)))
vis = visible_collections(vl, scn)

rows = {r['name']: r for r in man['objects']}
local = {o.name: o for o in bpy.data.objects if o.library is None}
real_rows = {k: v for k, v in rows.items() if not v.get('virtual')}
check(set(local) == set(real_rows), 'object name sets differ: only in file %s ; only in manifest %s' %
      (sorted(set(local) - set(real_rows))[:5], sorted(set(real_rows) - set(local))[:5]))
TOL_P, TOL_S = 2e-3, 2e-3
worst = 0.0
nbbox = nexp = ncnt = 0
for name, row in rows.items():
    base = row['owner'] if row.get('virtual') else name
    ob = local.get(base)
    if ob is None:
        continue
    m = meas.get(base)
    check(m is not None, 'no measurement for %s' % base)
    if m is None:
        continue
    if not row.get('virtual'):
        check(ob.type == row['type'], '%s type %s != %s' % (name, ob.type, row['type']))
        rule, reason = rule_export(ob, scn, vl, vis, m['own_f'])
        nexp += 1
        check(rule == row['should_export'], '%s should_export manifest=%s file-rule=%s (%s)' % (name, row['should_export'], rule, reason))
    # bbox
    if row.get('virtual'):
        bb = m['inst']
        nv, ni = m['inst_v'], m['inst_n']
    else:
        split = row['type'] != 'PARTICLE_INSTANCES' and any(r.get('owner') == name for r in rows.values())
        if split:
            bb = m['own']
            nv, ni = m['own_v'], 1
        else:
            bb = m['own']
            if m['inst'] is not None:
                bb = m['inst'] if ob.type == 'EMPTY' else _union(bb, m['inst'])
            nv = m['own_v'] + m['inst_v']
            ni = m['inst_n'] if m['inst_n'] else 1
    if bb is None:
        bb = ([0, 0, 0], [0, 0, 0])
    c = [(bb[0][i] + bb[1][i]) / 2 for i in range(3)]
    s = [bb[1][i] - bb[0][i] for i in range(3)]
    dc = max(abs(c[i] - row['world_bbox_center'][i]) for i in range(3))
    ds = max(abs(s[i] - row['world_bbox_size'][i]) for i in range(3))
    worst = max(worst, dc, ds)
    nbbox += 1
    if not check(dc <= TOL_P and ds <= TOL_S, '%s bbox centre/size differ: d_centre=%.4f d_size=%.4f manifest c=%s s=%s measured c=%s s=%s' %
                 (name, dc, ds, row['world_bbox_center'], row['world_bbox_size'], [round(x, 4) for x in c], [round(x, 4) for x in s])):
        pass
    ncnt += 1
    check(int(nv) == row['approx_vertex_count'], '%s vertex count %s != %s' % (name, nv, row['approx_vertex_count']))
    check(int(ni) == row['instances'], '%s instances %s != %s' % (name, ni, row['instances']))

# ---- analytic sanity checks: are the animated / constrained / driven things really where the maths says at the opened frame?
ana = []
F = scn.frame_current
dg = bpy.context.evaluated_depsgraph_get()


def wpos(name):
    return local[name].evaluated_get(dg).matrix_world.translation.copy()


def ana_check(label, ok, detail):
    ana.append((label, bool(ok), detail))
    check(ok, 'analytic: %s: %s' % (label, detail))


Rw = Matrix.Translation((100, 60, 0)) @ Matrix.Rotation(math.radians(20), 4, 'Z')
hub_rest = Rw @ Matrix.Translation((0, 0, 17.0))
scn.frame_set(F)
theta = local['FW_Hub'].rotation_euler[1]
ana_check('ferris hub: keyed LINEAR 0 -> 2pi over frames 1-241', abs(theta - 2 * math.pi * (F - 1) / 240.0) < 1e-5, 'angle %.5f rad' % theta)
worstg = 0.0
for k in range(12):
    a_ = 2 * math.pi * k / 12 + 0.1
    rest = Rw @ Vector((13.0 * math.cos(a_), 0, 17.0 + 13.0 * math.sin(a_)))
    exp = hub_rest @ Matrix.Rotation(theta, 4, 'Y') @ hub_rest.inverted() @ rest
    worstg = max(worstg, (wpos('FW_Gondola_%02d' % k) - exp).length)
ana_check('Ferris wheel gondolas (Child Of + keyed hub, 12 pcs)', worstg < 2e-3, 'worst error %.5f m (hub angle %.3f rad)' % (worstg, theta))
a5 = 2 * math.pi * 5 / 24
lamp_exp = hub_rest @ Matrix.Rotation(theta, 4, 'Y') @ Vector((13.0 * math.cos(a5), 1.6, 13.0 * math.sin(a5)))
ana_check('wheel lamp with Ctrl+P-style parent inverse follows the spinning hub', (wpos('FW_Lamp_05_1') - lamp_exp).length < 2e-3,
          'error %.5f m' % (wpos('FW_Lamp_05_1') - lamp_exp).length)
cw = local['Stall_01_Counter'].evaluated_get(dg).matrix_world @ Vector((-0.8, 0, 0.95))
ana_check('cups with non-identity parent inverse keep their place on the counter', (wpos('Stall_01_Cups') - cw).length < 2e-3, 'error %.5f m' % (wpos('Stall_01_Cups') - cw).length)
lz = local['MS_Lift_Platform'].location.z
ana_check('lift is not at its rest height (keyed, ease interpolation)', abs(lz - 1.25) > 0.5, 'animated z=%.4f' % lz)
ana_check('lift platform height (keyed)', abs(wpos('MS_Lift_Platform').z - lz) < 2e-3, 'z=%.4f expected %.4f' % (wpos('MS_Lift_Platform').z, lz))
ana_check('lift rider follows (Child Of)', abs(wpos('MS_Dancer_0').z - (1.65 + lz - 1.25)) < 2e-3, 'z=%.4f expected %.4f' % (wpos('MS_Dancer_0').z, 1.65 + lz - 1.25))
ana_check('balloon (driver expression)', abs(wpos('Balloon_03').z - (8 + 0.9 * math.sin(F * 0.11 + 3 * 0.8))) < 2e-3,
          'z=%.4f expected %.4f' % (wpos('Balloon_03').z, 8 + 0.9 * math.sin(F * 0.11 + 2.4)))
ana_check('balloon string (Copy Location of a driven object)', abs(wpos('Balloon_String_03').z - (wpos('Balloon_03').z - 0.66)) < 2e-3,
          'z=%.4f expected %.4f' % (wpos('Balloon_String_03').z, wpos('Balloon_03').z - 0.66))
ana_check('person keyed jump (frame 37 key = 0.22)', abs(wpos('Person_000').z - 0.22) < 2e-3, 'z=%.4f' % wpos('Person_000').z)
ana_check('person driven jump', abs(wpos('Person_001').z - abs(math.sin(F * 0.3 + 1 * 0.37)) * 0.18) < 2e-3,
          'z=%.4f expected %.4f' % (wpos('Person_001').z, abs(math.sin(F * 0.3 + 0.37)) * 0.18))
v = 1.5 + (0.3 - 1.5) * (F - 25) / 24.0
fb = rows['MS_Pyro_Flame_0']['world_bbox_size']
ana_check('pyro flame scale keyed (25:1.5 -> 49:0.3)', abs(fb[2] - v) < 2e-3, 'height %.4f expected %.4f' % (fb[2], v))
dpos = wpos('Drone_Cam')
ana_check('drone on its closed Bezier path (Follow Path)', 60 < math.hypot(dpos.x, dpos.y) < 100 and 30 < dpos.z < 42 and dpos.length > 60, 'pos=%s' % [round(x, 2) for x in dpos])
ppos = wpos('Parade_Float')
ana_check('parade float on its oval path', abs(ppos.x) < 46 and -70 < ppos.y < -8 and 0.2 < ppos.z < 0.8, 'pos=%s' % [round(x, 2) for x in ppos])
ban = local['Banner_0']
bme = ban.evaluated_get(dg).data
kb = ban.data.shape_keys.key_blocks
val = kb['Wave'].value
maxd = 0.0
if val is not None:
    for i in range(0, len(bme.vertices), 7):
        e = Vector(bme.vertices[i].co)
        exp = Vector(kb['Basis'].data[i].co) + val * (Vector(kb['Wave'].data[i].co) - Vector(kb['Basis'].data[i].co))
        maxd = max(maxd, (e - exp).length)
    ana_check('shape-key banner (animated key value %.3f)' % val, maxd < 2e-3, 'max vertex error %.5f' % maxd)
ana_check('Build modifier shows part of the strip', 0 < rows['MS_LED_Ticker']['approx_vertex_count'] < 183, 'verts %d of 183' % rows['MS_LED_Ticker']['approx_vertex_count'])
ana_check('Array count driven by a custom property (34 modules x 2.5 m)', 80 < rows['Barrier_Front']['world_bbox_size'][0] < 90, 'size x=%.2f' % rows['Barrier_Front']['world_bbox_size'][0])
ana_check('fence from Array(fit curve)+Curve along a guide', rows['Fence_Along_Path']['world_bbox_size'][0] > 70, 'size x=%.2f' % rows['Fence_Along_Path']['world_bbox_size'][0])
ana_check('mirror gate is symmetric (7.2 m wide)', abs(rows['Gate_Half']['world_bbox_center'][0]) < 1e-3 and abs(rows['Gate_Half']['world_bbox_size'][0] - 7.2) < 1e-3,
          'centre x=%.4f size x=%.3f' % (rows['Gate_Half']['world_bbox_center'][0], rows['Gate_Half']['world_bbox_size'][0]))
fl = rows['Flag_00']['world_bbox_size']
ana_check('cloth flag from baked cache is not flat (wind along Y)', fl[1] > 0.1, 'size=%s' % fl)
tp = local['Turbine_0'].evaluated_get(dg).matrix_world.translation
hit = local['Terrain'].ray_cast(Vector((tp.x, tp.y, 200)), Vector((0, 0, -1)), depsgraph=dg)
ana_check('Shrinkwrap constraint drops the turbine root onto the terrain', hit[0] and abs(hit[1].z - wpos('Turbine_0').z) < 0.05, 'root z=%.3f terrain z=%.3f' % (wpos('Turbine_0').z, hit[1].z if hit[0] else -999))
ter = rows['Terrain']
ana_check('terrain displaced (hills up to ~5 m, valleys below 0)', ter['world_bbox_size'][2] > 5.0, 'bbox z size %.2f centre %.2f' % (ter['world_bbox_size'][2], ter['world_bbox_center'][2]))
pr = rows['Tree_Emitter_West#particles']
ana_check('hidden-emitter particles: 140 instances inside the emitter patch', pr['instances'] == 140 and abs(pr['world_bbox_center'][0] + 112) < 14 and abs(pr['world_bbox_center'][1] - 30) < 36,
          'instances %d centre %s' % (pr['instances'], pr['world_bbox_center']))
ana_check('nested speaker instance = 12 leaf meshes', rows['MS_PA_L_0']['instances'] == 12, 'instances %d' % rows['MS_PA_L_0']['instances'])
print('ANALYTIC CHECKS: %d/%d ok' % (sum(1 for a_ in ana if a_[1]), len(ana)))
for lab, ok_, det in ana:
    print('  [%s] %s -- %s' % ('ok' if ok_ else 'FAIL', lab, det))

# ---- feature counts in the re-opened file
def depth(o):
    d = 1
    while o.parent is not None:
        o = o.parent
        d += 1
    return d

objs = list(local.values())
maxd = max(depth(o) for o in objs)
mats_used = [m for m in bpy.data.materials if m.users > 0 and m.library is None]
img_files = [i for i in bpy.data.images if i.source == 'FILE']
missing = [i.name for i in img_files if not os.path.exists(bpy.path.abspath(i.filepath))]
big = [i.name for i in img_files if max(i.size) >= 4096]
verts_mesh = 0
types = collections.Counter(o.type for o in objs)
cons = collections.Counter(c.type for o in objs for c in o.constraints)
mods = collections.Counter(md.type for o in objs for md in o.modifiers)
ndrv = sum(len(o.animation_data.drivers) for o in objs if o.animation_data) + \
    sum(len(md.id_data.animation_data.drivers) if False else 0 for md in [])
nkeyed = sum(1 for o in objs if o.animation_data and o.animation_data.action)
nest = 0
def inst_depth(col, d=1, seen=()):
    best = d
    for o in col.objects:
        if o.instance_type == 'COLLECTION' and o.instance_collection is not None and o.instance_collection.name not in seen:
            best = max(best, inst_depth(o.instance_collection, d + 1, seen + (col.name,)))
    return best
for o in objs:
    if o.instance_type == 'COLLECTION' and o.instance_collection is not None and o.library is None:
        nest = max(nest, inst_depth(o.instance_collection, 1))
libs = [(l.name, l.filepath) for l in bpy.data.libraries]
overrides = [o.name for o in objs if o.override_library is not None]
hair = [o for o in objs if o.type == 'CURVES']
parts = [o for o in objs if len(o.particle_systems)]
gnmods = [o for o in objs if any(md.type == 'NODES' for md in o.modifiers)]
cloth = [o for o in objs if any(md.type == 'CLOTH' for md in o.modifiers)]
baked = [o for o in cloth if o.modifiers['Cloth'].point_cache.is_baked]
shp = [o for o in objs if o.type == 'MESH' and o.data.shape_keys is not None]
summary = dict(blender=bpy.app.version_string, objects=len(objs), rows=len(rows), should_export=sum(1 for r in rows.values() if r['should_export']),
               materials_used=len(mats_used), images=len(img_files), images_4096=len(big), images_missing=missing, hierarchy_max_depth=maxd,
               nested_collection_instance_depth=nest, constraints=dict(cons), modifiers=dict(mods), types=dict(types),
               objects_with_drivers=sum(1 for o in objs if o.animation_data and o.animation_data.drivers), objects_with_action=nkeyed,
               libraries=libs, library_override_objects=len(overrides), curves_objects=len(hair), particle_emitters=len(parts),
               gn_objects=len(gnmods), cloth_objects=len(cloth), cloth_baked=len(baked), shape_key_objects=len(shp),
               scenes=[s.name for s in bpy.data.scenes], view_layers=[v.name for v in scn.view_layers],
               bbox_rows_checked=nbbox, worst_bbox_diff=round(worst, 6), manifest_stats=man.get('stats'))
check(len(objs) >= 1000, 'objects < 1000')
check(len(mats_used) >= 200, 'materials < 200 (%d)' % len(mats_used))
check(len(img_files) >= 60, 'images < 60')
check(maxd >= 5, 'hierarchy depth < 5')
check(nest >= 3, 'nested collection instance depth < 3 (%d)' % nest)
check(not missing, 'missing images: %s' % missing[:5])
check(all(p.startswith('//') for _, p in libs), 'library path not relative: %s' % libs)
print('SUMMARY ' + json.dumps(summary, ensure_ascii=False))
res = {'ok': not fails, 'fail_count': len(fails), 'fails': fails[:80], 'summary': summary}
with open(os.path.join(folder, 'verify_result.json'), 'w', encoding='utf-8') as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
print('VERIFY RESULT: %s  (%d failures, bbox rows checked %d, worst diff %.6f)' % ('PASS' if not fails else 'FAIL', len(fails), nbbox, worst))
for m_ in fails[:40]:
    print('  FAIL', m_)
