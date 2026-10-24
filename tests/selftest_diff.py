# -*- coding: utf-8 -*-
"""
selftest_diff.py  --  差分テスト(diff_vs_v01.py)自身のテスト: 実際の v0.2 出力を1箇所だけ壊して、狙った項目が FAIL になるか

    blender -b --factory-startup -P tests/selftest_diff.py -- <v0.1 の出力フォルダ> <v0.2 の出力フォルダ> <作業フォルダ>

壊し方(担当A の reader/writer で PMX を読み書きして作る。stage2pmx の変換結果そのものは使うだけ):
  位置をずらす / 面の向きを裏返す / 半透明を不透明にする / 片面を両面にする / 輪郭線をオンにする / UV を2倍にする /
  画像を真っ黒にする / report の baked フラグを変える / report の材質名を変える
元のまま(壊さない)では FAIL が 0 であることも確認する。終了コード 0=すべて期待どおり。
"""

import importlib
import json
import os
import shutil
import sys
import types

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import s2p_scenelib as L  # noqa: E402
import s2p_testlib as TL  # noqa: E402
import diff_vs_v01 as D  # noqa: E402


def _load_a_modules():
    pkg_name = "_s2p_pmxio"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [TL.STAGE2PMX_DIR]
        sys.modules[pkg_name] = pkg
    return importlib.import_module(pkg_name + ".pmx_reader"), importlib.import_module(pkg_name + ".pmx_writer")


def material_range(model, name):
    s = 0
    for i, m in enumerate(model.materials):
        n = m.face_count
        if m.name == name:
            return i, s, s + n
        s += n
    raise KeyError(name)


def main():
    argv = sys.argv
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    if len(rest) < 3:
        raise SystemExit("引数: -- <v0.1 の出力> <v0.2 の出力> <作業フォルダ>")
    v01, v02, work = (os.path.abspath(x) for x in rest[:3])
    reader, writer = _load_a_modules()
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)
    bad = []
    log = []

    def fresh(tag):
        d = os.path.join(work, tag)
        shutil.copytree(v02, d)
        return d

    def pmx_of(d):
        return os.path.join(d, [f for f in os.listdir(d) if f.lower().endswith(".pmx")][0])

    def mutate_pmx(d, fn):
        p = pmx_of(d)
        m = reader.load(p)
        fn(m)
        writer.save(p, m)

    cur_dir = [None]

    def pmx_name_of(src):
        """v0.2 の PMX 材質名(元の材質名 src の最初の1つ)"""
        rep = json.load(open(os.path.join(cur_dir[0], "report.json"), encoding="utf-8"))
        return [r["pmx_name"] for r in rep["materials"] if r["source_material"] == src][0]

    # --- 壊し方 ---
    def shift_positions(src, dx):
        def f(m):
            i, s, e = material_range(m, pmx_name_of(src))
            vs = np.unique(m.faces[s:e])
            pos = np.array(m.positions, dtype=np.float32)
            pos[vs, 0] += 12.5
            m.positions = pos
        return f

    def flip_faces(src):
        def f(m):
            i, s, e = material_range(m, pmx_name_of(src))
            faces = np.array(m.faces)
            faces[s:e] = faces[s:e][:, [0, 2, 1]]
            m.faces = faces
        return f

    def set_mat(src, **kw):
        def f(m):
            i, s, e = material_range(m, pmx_name_of(src))
            for k, v in kw.items():
                if k == "alpha":
                    d = list(m.materials[i].diffuse)
                    d[3] = v
                    m.materials[i].diffuse = tuple(d)
                else:
                    setattr(m.materials[i], k, v)
        return f

    def scale_uv(src):
        def f(m):
            i, s, e = material_range(m, pmx_name_of(src))
            vs = np.unique(m.faces[s:e])
            uv = np.array(m.uvs, dtype=np.float32)
            uv[vs] *= 2.0
            m.uvs = uv
        return f

    def black_texture(src):
        def f(d):
            rep = json.load(open(os.path.join(d, "report.json"), encoding="utf-8"))
            tex = [r["texture"] for r in rep["materials"] if r["source_material"] == src and r["texture"]][0]
            p = os.path.join(d, tex.replace("\\", os.sep))
            img = L.make_image_file("blk", L.tex_solid(16, 16, (0, 0, 0)), p)
        return f

    def report_edit(fn):
        def f(d):
            rp = os.path.join(d, "report.json")
            rep = json.load(open(rp, encoding="utf-8"))
            fn(rep)
            json.dump(rep, open(rp, "w", encoding="utf-8"), ensure_ascii=False)
        return f

    def rename_source(rep):
        for r in rep["materials"]:
            if r["source_material"] == "T01_floor":
                r["source_material"] = "T01_renamed"

    def unbake(rep):
        for r in rep["materials"]:
            if r["source_material"] == "T14_vertex_color":
                r["baked"] = False

    cases = [
        ("none", "壊さない(元のまま)", None, None, set()),
        ("shift", "位置をずらす(T01_floor を +1m)", shift_positions("T01_floor", 12.5), None, {"D.T01_floor.positions"}),
        ("flip", "面の向きを裏返す(T22_nonuniform)", flip_faces("T22_nonuniform"), None, {"D.T22_nonuniform.face_orientation"}),
        ("alpha", "半透明を不透明にする(T04_glass)", set_mat("T04_glass", alpha=1.0), None, {"D.T04_glass.material_values"}),
        ("double", "片面を両面にする(T13b_backface_on)", set_mat("T13b_backface_on", double_sided=True), None, {"D.T13b_backface_on.material_values"}),
        ("edge", "輪郭線をオンにする(T16_edge_trap)", set_mat("T16_edge_trap", edge=True), None, {"D.T16_edge_trap.material_values"}),
        ("uv", "UV を2倍にする(T01_floor)", scale_uv("T01_floor"), None, {"D.T01_floor.uv_range"}),
        ("black", "画像を真っ黒にする(T01_floor)", None, black_texture("T01_floor"), {"D.T01_floor.image_content"}),
        ("unbake", "report の baked フラグを変える(T14)", None, report_edit(unbake), {"D.T14_vertex_color.texture"}),
        ("rename", "report の材質名を変える(T01_floor)", None, report_edit(rename_source), {"D.(all).material_set"}),
    ]
    for cid, desc, pmx_fn, dir_fn, want in cases:
        d = fresh(cid)
        cur_dir[0] = d
        if pmx_fn:
            mutate_pmx(d, pmx_fn)
        if dir_fn:
            dir_fn(d)
        R = D.run(v01, d, {})
        failed = {it["id"] for it in R.items if it["status"] == "FAIL"}
        if cid == "none":
            ok = not failed
            note = "FAIL なし" if ok else f"FAIL が出た: {sorted(failed)[:4]}"
        else:
            ok = want <= failed
            note = f"狙い {sorted(want)}" + ("" if ok else f" 見逃し={sorted(want - failed)} 実際のFAIL={sorted(failed)[:4]}")
        print(f"[selftest_diff][{'ok  ' if ok else 'MISS'}] {cid}: {desc}  → {note}")
        if not ok:
            bad.append(f"{cid}: {note}")
        log.append({"id": cid, "ok": ok, "want": sorted(want), "failed": sorted(failed)})
    json.dump({"problems": bad, "log": log}, open(os.path.join(work, "selftest_diff_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    if bad:
        print("[selftest_diff] NG:")
        for b in bad:
            print("  - " + b)
        return 1
    print("[selftest_diff] ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
