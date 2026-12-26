# -*- coding: utf-8 -*-
"""
parts.py
--------
「パーツ」の決め方と、パーツごとのボーン・「非表示」材質モーフ・表示枠。

  パーツ = 一番上の親オブジェクト（インスタンスは、複製を出している持ち主のパーツ）。
  ただし、形を持たない束ね用の親(Empty)が頂点の半分以上を抱えているときは、その1つ下の階層をパーツにする
  (会場全体が1つの Empty の子になっていると、パーツが1つに潰れて動かす・隠すに使えないため)。
  パーツが多すぎるとき（既定 100 超）は、第1階層のコレクション単位にまとめる。
  ボーンの位置はパーツの原点（コレクションでまとめた場合は、そのパーツの底面の中心）。
  MMD での使い方: パーツを動かす = ボーン / パーツを隠す = 表情パネル「その他」のモーフ

名前は VMD モーションの名前欄(15 バイト・cp932)に収まるように整え、重複しないようにする。
"""

import bpy

from .i18n import T
from .pmx_writer import NameAllocator

ROOT_BONE = "全ての親"  # noqa: i18n
ROOT_BONE_E = "Root"
HIDE_PREFIX = "消_"          # 「非表示」モーフの名前の頭（15バイトの中で短く済ませるため）  # noqa: i18n
SCENE_ROOT_LABEL = "シーン直下"  # noqa: i18n


class Part:
    def __init__(self, key, name):
        self.key = key
        self.name = name                 # 表示名（元のオブジェクト名 or コレクション名）
        self.top_object = None           # 元の一番上の親オブジェクト名（コレクション単位のときは None）
        self.sources = []                # このパーツに入った持ち主オブジェクト名
        self.bone_index = None
        self.morph_index = None
        self.bone_name = None
        self.morph_name = None
        self.vertex_count = 0
        self.origin = None               # ワールド座標 (x,y,z) | None（None は頂点の底面中心で決める）
        self.pmx_file = None
        self.order = 0

    def add_source(self, name):
        if name not in self.sources:
            self.sources.append(name)


def _top_ancestor(obj):
    seen = set()
    while obj.parent is not None and obj.name not in seen:
        seen.add(obj.name)
        obj = obj.parent
    return obj


def _collection_paths(scene):
    """オブジェクト名 -> シーンコレクションから、そのオブジェクトが直接入っているコレクションまでの名前の並び(最初に見つかった経路)。
    シーンコレクション直下に置かれたオブジェクトは空のリスト。"""
    paths = {}

    def rec(coll, path):
        for o in coll.objects:
            paths.setdefault(o.name, path)
        for c in coll.children:
            rec(c, path + [c.name])

    rec(scene.collection, [])
    return paths


def _collection_group_map(scene, top_names):
    """パーツにするオブジェクト(top_names)ごとの、まとめ先コレクション名。
    ふつうはシーンコレクション直下(第1階層)のコレクション。ただし、パーツにするものが全部1つのコレクション(例: 'Stage')の下に入っていて
    第1階層では1パーツに潰れて役に立たないときは、2つ以上に分かれる最初の階層まで下へ進む。"""
    paths = _collection_paths(scene)
    path_of = {n: paths.get(n, []) for n in top_names}
    max_depth = max((len(p) for p in path_of.values()), default=0)
    depth = 1
    while depth < max_depth and len({tuple(p[:depth]) for p in path_of.values()}) < 2:
        depth += 1
    out = {}
    for n, p in path_of.items():
        out[n] = p[min(depth, len(p)) - 1] if p else SCENE_ROOT_LABEL
    return out


DOMINANT_SHARE = 0.5        # 1つの束ね用の親が、頂点のこれより多くを抱えていたら、1つ下の階層に割る


def _owner_object(pl):
    ob = getattr(pl, "owner_ref", None)
    if ob is None:
        ob = bpy.data.objects.get(pl.owner)
    return ob


def _descend_dominant_roots(col, top_ob_of, owner_obj, notes):
    """形を持たない束ね用の親(Empty など)が頂点の半分以上を抱えているとき、その1つ下の階層を新しい『一番上』にする(必要なだけ繰り返す)。
    top_ob_of(持ち主ID -> 一番上のオブジェクト)をその場で書き換える。戻り値: 割った親の名前の一覧。"""
    weight = {}
    for pl in col.placements:
        g = col.geoms.get(pl.key)
        weight[pl.owner_id] = weight.get(pl.owner_id, 0) + (g.vertex_count if g is not None else 0)
    total = float(sum(weight.values())) or 1.0
    own_geom_ids = set(weight)
    done = []
    for _ in range(8):
        groups = {}
        for k, top in top_ob_of.items():
            if top is not None:
                groups.setdefault(top.name_full, []).append(k)
        if not groups:
            break
        tid, ks = max(groups.items(), key=lambda kv: sum(weight.get(k, 0) for k in kv[1]))
        share = sum(weight.get(k, 0) for k in ks) / total
        top = top_ob_of[ks[0]]
        if share <= DOMINANT_SHARE or len(ks) < 2 or top.name_full in own_geom_ids:
            break
        new_top = {}
        for k in ks:
            ob = owner_obj.get(k)
            child = ob
            guard = 0
            while child is not None and child.parent is not None and child.parent != top and guard < 1000:
                child = child.parent
                guard += 1
            new_top[k] = child if (child is not None and child.parent == top) else top
        if len({(c.name_full if c is not None else "") for c in new_top.values()}) < 2:
            break
        for k, c in new_top.items():
            top_ob_of[k] = c
        done.append((top.name, round(share * 100), len({c.name_full for c in new_top.values()})))
    return done


def assign_parts(col, scene, opts, notes):
    """全ての配置(Placement)にパーツを割り当てる。
    戻り値: (parts: [Part]（順序つき）, placement_parts: [Part]（col.placements と同じ並び）)"""
    # 持ち主 -> 一番上の親。別ファイルからリンクした同名の別物を取り違えないよう、Blender が名前+ファイルで一意に決める name_full で持ち主を区別する
    top_ob_of = {}
    owner_obj = {}
    for p in col.placements:
        if p.owner_id in top_ob_of:
            continue
        ob = _owner_object(p)
        owner_obj[p.owner_id] = ob
        top_ob_of[p.owner_id] = _top_ancestor(ob) if ob is not None else None

    descended = []
    if opts.part_group in ("auto", "collection"):
        descended = _descend_dominant_roots(col, top_ob_of, owner_obj, notes)
        for name, pct, n in descended:
            notes.fixed(
                T("The top-level parent '%s' was a grouping object with no shape of its own and held %d%% of the vertices. To avoid collapsing into one part, the %d objects one level below it were made into parts") % (name, pct, n),
                T("The top-level parent '%s' is a grouping object with no shape of its own and holds %d%% of the vertices. To avoid collapsing into one part, the %d objects one level below it will be made into parts") % (name, pct, n),
            )

    # 一番上のオブジェクトの表示名(同名の別物があるときだけ、リンク元のファイル名を添えて見分ける)
    tops = {}
    for k, top in top_ob_of.items():
        tid = top.name_full if top is not None else k
        tops[tid] = top
    name_count = {}
    for tid, top in tops.items():
        nm = top.name if top is not None else tid
        name_count[nm] = name_count.get(nm, 0) + 1

    def display(tid):
        top = tops[tid]
        if top is None:
            return tid
        if name_count.get(top.name, 0) > 1 and getattr(top, "library", None) is not None:
            import os
            lib = os.path.splitext(os.path.basename(top.library.filepath))[0] or "lib"
            return "%s(%s)" % (top.name, lib)
        return top.name

    top_id_of = {k: (top.name_full if top is not None else k) for k, top in top_ob_of.items()}

    def build(mode):
        parts = {}
        coll_map = _collection_group_map(scene, set(top.name for top in tops.values() if top is not None)) if mode == "collection" else None
        result = []
        for p in col.placements:
            tid = top_id_of[p.owner_id]
            top = tops[tid]
            key = tid if mode == "object" else (coll_map.get(top.name, SCENE_ROOT_LABEL) if top is not None else SCENE_ROOT_LABEL)
            part = parts.get(key)
            if part is None:
                part = Part(key, display(tid) if mode == "object" else key)
                if mode == "object":
                    part.top_object = top.name if top is not None else tid
                    if top is not None:
                        m = top.matrix_world
                        part.origin = (float(m[0][3]), float(m[1][3]), float(m[2][3]))
                parts[key] = part
            part.add_source(p.owner)
            result.append(part)
        return parts, result

    mode = opts.part_group
    by_collection = mode == "collection"
    parts, placement_parts = build("object" if mode in ("auto", "object") else "collection")
    if mode == "auto" and len(parts) > opts.part_limit:
        n_before = len(parts)
        parts, placement_parts = build("collection")
        by_collection = True
        notes.warn(
            T("There were many parts (top-level parent objects): %d (limit %d), so they were grouped into %d parts by collection. Bones and hide morphs are made for these %d parts, so objects cannot be moved or hidden one by one. To handle them one by one, set 'Part grouping' under 'Advanced settings' in the sidebar to 'By top-level object' and convert again (on the command line: --part-group object)")
            % (n_before, opts.part_limit, len(parts), len(parts)),
            plan=T("There are many parts (top-level parent objects): %d (limit %d), so converting will group them into %d parts by collection. Objects cannot be moved or hidden one by one. To handle them one by one, set 'Part grouping' under 'Advanced settings' to 'By top-level object' (on the command line: --part-group object)") % (n_before, opts.part_limit, len(parts)),
        )
    if by_collection and len(parts) == 1 and len(col.placements) > 1:
        notes.warn(
            T("Everything is grouped into one part ('%s'). Because the collections are not split, there is "
              'only one bone and one hide morph for the whole stage. To move or hide pieces separately, split '
              'the objects into collections or group them by parenting in Blender, then convert again')
            % next(iter(parts)),
            plan=T("Everything will be grouped into one part ('%s'). Because the collections are not split, there "
                   'will be only one bone and one hide morph for the whole stage. To move or hide pieces '
                   'separately, split the objects into collections or group them by parenting in Blender') % next(iter(parts)),
        )

    # 1つのパーツが頂点の半分以上を占めるなら、動かす・隠すの単位として偏っているので知らせる
    if len(parts) > 1:
        wsum = {}
        tot = 0
        for pl, part in zip(col.placements, placement_parts):
            g = col.geoms.get(pl.key)
            w = g.vertex_count if g is not None else 0
            wsum[part.key] = wsum.get(part.key, 0) + w
            tot += w
        if tot:
            big_key, big_w = max(wsum.items(), key=lambda kv: kv[1])
            big = parts[big_key]
            if big_w / float(tot) > DOMINANT_SHARE and len(big.sources) >= 2:   # 1つのオブジェクトだけのパーツは、これ以上分けようがない
                notes.warn(
                    T("Part '%s' holds %d%% of the vertices. This part can only be moved or hidden with one bone and one hide morph. To handle it in pieces, divide it by changing the object parenting or collections in Blender, then convert again (you can also try switching 'Part grouping' under 'Advanced settings' to 'By top-level object' or 'By top-level collection'; on the command line: --part-group object / collection)")
                    % (big.name, round(100.0 * big_w / tot)),
                    plan=T("Part '%s' holds %d%% of the vertices. This part can only be moved or hidden with one bone and one hide morph. To handle it in pieces, divide it by changing the object parenting or collections in Blender (on the command line: --part-group object / collection)")
                         % (big.name, round(100.0 * big_w / tot)),
                )

    # 順序: scene.objects の並び（アウトライナーの順）
    def order_of(part):
        if part.top_object is not None:
            return col.object_order.get(part.top_object, 10 ** 9)
        return min((col.object_order.get(s, 10 ** 9) for s in part.sources), default=10 ** 9)

    ordered = sorted(parts.values(), key=lambda p: (order_of(p), p.name.lower()))
    for i, p in enumerate(ordered):
        p.order = i
    return ordered, placement_parts


def allocate_names(parts_in_file, opts):
    """1つの PMX ファイルに入るパーツのボーン名・モーフ名を決める（15 バイト・重複なし）。"""
    bone_alloc = NameAllocator()
    bone_alloc.alloc(ROOT_BONE)
    morph_alloc = NameAllocator()
    for p in parts_in_file:
        if opts.part_bones:
            p.bone_name = bone_alloc.alloc(p.name, fallback="Part")
        if opts.part_morphs:
            p.morph_name = morph_alloc.alloc(HIDE_PREFIX + p.name, fallback=HIDE_PREFIX + "Part")
