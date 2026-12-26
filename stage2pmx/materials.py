# -*- coding: utf-8 -*-
"""
materials.py
------------
Blender の材質を PMX の材質に仕立てる。

1. classify(mat)      … 材質のノードをたどって SIMPLE_IMAGE / FLAT / COMPLEX に分類する（読み取りのみ）
2. Resolver          … (ジオメトリ, 材質スロット) ごとに PMX 材質の「型(Variant)」を決める。
                        - SIMPLE_IMAGE: 画像を textures/ へ書き出し、使う UV マップと Mapping の変換を決める
                        - COMPLEX:     bake.py で Cycles により画像にする（照明なしの色。アルファが絡めばアルファも）
                        - FLAT:        単色
3. apply_mapping()   … Mapping ノードの変換を UV に反映する（build.py が使う）

v0.1 の分類（Reroute・Mix Shader・Transparent の扱いはレビューで直した版）を土台に、
Normal マップなど別入力の画像を色として拾わない / ベース色が画像1枚で表せないものは COMPLEX にする、を徹底している。
"""

import math

import bpy
import numpy as np

from .i18n import T
from .images import split_name

KIND_SIMPLE = "SIMPLE_IMAGE"
KIND_FLAT = "FLAT"
KIND_COMPLEX = "COMPLEX"
KIND_NONE = "NONE"

ALPHA_OPAQUE = "OPAQUE"
ALPHA_VALUE = "VALUE"
ALPHA_IMAGE = "IMAGE_ALPHA"

DRAW_OPAQUE = 0       # 不透明
DRAW_IMAGE_ALPHA = 1  # 画像の透明部分を使うもの
DRAW_TRANSLUCENT = 2  # 半透明

# 既定値（v0.1 と同じ考え方。MMD Tools のエクスポータが書く既定値に合わせている）
DEFAULT_SPECULAR = (0.2, 0.2, 0.2)
DEFAULT_SHININESS = 5.0
NONE_MATERIAL_NAME = "(材質なし)"  # noqa: i18n
GRAY = (0.8, 0.8, 0.8)

_VERSION_5 = bpy.app.version >= (5, 0, 0)


# ---------------------------------------------------------------------------
# ノードをたどる道具
# ---------------------------------------------------------------------------

def _resolve_link(inp):
    """入力ソケットの接続元を、Reroute（中継点）を飛ばして辿る。(node, from_socket) か None。"""
    if inp is None or not inp.is_linked:
        return None
    link = inp.links[0]
    node, fs = link.from_node, link.from_socket
    guard = 0
    while node.type == "REROUTE" and guard < 32:
        guard += 1
        i0 = node.inputs[0]
        if not i0.is_linked:
            return None
        link = i0.links[0]
        node, fs = link.from_node, link.from_socket
    return node, fs


def output_node(nt):
    """Material Output（Cycles/全て向け）。アクティブなものを優先。"""
    outs = [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    if not outs:
        return None
    for pred in (
        lambda n: n.is_active_output and n.target in ("ALL", "CYCLES"),
        lambda n: n.target in ("ALL", "CYCLES"),
        lambda n: True,
    ):
        c = [n for n in outs if pred(n)]
        if c:
            return c[0]
    return None


def node_tree_of(mat):
    """ノード材質ならその node_tree、そうでなければ None（5.x では常にノード）。"""
    if mat is None:
        return None
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return None
    if _VERSION_5:
        return nt
    return nt if getattr(mat, "use_nodes", True) else None   # use_nodes は 6.0 で削除予定


# ノードの名前(英語の表示名)を、初心者に意味が通る説明つきの名前にする(日本語は i18n の辞書で)
_NODE_JA = {
    "Group": "'Group' node (node group)",
    "Mix": "'Mix' node (color mix)",
    "Mix Shader": "'Mix Shader' node",
    "Add Shader": "'Add Shader' node",
    "Color Attribute": "'Color Attribute' node (vertex colors)",
    "Color Ramp": "'Color Ramp' node",
    "Noise Texture": "'Noise Texture' node",
    "Voronoi Texture": "'Voronoi Texture' node",
    "Checker Texture": "'Checker Texture' node",
    "Brick Texture": "'Brick Texture' node",
    "Gradient Texture": "'Gradient Texture' node",
    "Wave Texture": "'Wave Texture' node",
    "Magic Texture": "'Magic Texture' node",
    "Gabor Texture": "'Gabor Texture' node",
    "Image Texture": "'Image Texture' node",
    "Texture Coordinate": "'Texture Coordinate' node",
    "Attribute": "'Attribute' node",
    "Hue/Saturation/Value": "'Hue/Saturation/Value' node",
    "Invert Color": "'Invert Color' node",
    "Bright/Contrast": "'Bright/Contrast' node",
    "Math": "'Math' node",
    "Separate Color": "'Separate Color' node",
    "Combine Color": "'Combine Color' node",
}


def _node_label(node):
    try:
        label = node.bl_label or node.bl_idname
    except Exception:  # noqa: BLE001
        label = node.bl_idname
    return T(_NODE_JA[label]) if label in _NODE_JA else label


# ---------------------------------------------------------------------------
# 表面シェーダーの解析（色の入力 / アルファ）
# ---------------------------------------------------------------------------

def _alpha_const(v):
    return {"kind": "VALUE", "value": float(v), "node": None, "socket": None, "invert": False}


def _alpha_from_input(inp):
    """Principled の Alpha 入力などを調べる。"""
    if inp is None:
        return _alpha_const(1.0)
    if not inp.is_linked:
        return _alpha_const(inp.default_value)
    r = _resolve_link(inp)
    if r is None:
        return _alpha_const(inp.default_value)
    node, fs = r
    if node.bl_idname == "ShaderNodeTexImage" and fs.name == "Alpha":
        return {"kind": "IMAGE", "value": 1.0, "node": node, "socket": fs, "invert": False}
    return {"kind": "SOCKET", "value": 1.0, "node": node, "socket": fs, "invert": False}


_TRANSPARENT_BSDF = "ShaderNodeBsdfTransparent"
GLASS_ALPHA = 0.3         # Glass BSDF を半透明で近似するときの不透明度


def _analyze_surface(node, depth=0):
    """表面シェーダー node を調べる。
    戻り値 dict: color_input（色の入力ソケット or None）, alpha（上の _alpha_*）,
                 reasons（画像1枚で表せない理由）, transmission（Principled の透過率）"""
    res = {"color_input": None, "alpha": _alpha_const(1.0), "reasons": [], "transmission": 0.0, "node": node}
    if node is None or depth > 8:
        res["reasons"].append(T("Surface shader not found"))
        return res
    bl = node.bl_idname

    if bl == "ShaderNodeBsdfPrincipled":
        res["color_input"] = node.inputs.get("Base Color")
        res["alpha"] = _alpha_from_input(node.inputs.get("Alpha"))
        t = node.inputs.get("Transmission Weight") or node.inputs.get("Transmission")
        if t is not None and not t.is_linked:
            try:
                res["transmission"] = float(t.default_value)
            except Exception:  # noqa: BLE001
                pass
        return res

    if bl in ("ShaderNodeMixShader", "ShaderNodeAddShader"):
        shader_inputs = [s for s in node.inputs if s.type == "SHADER"]
        branches = []
        for s in shader_inputs:
            r = _resolve_link(s)
            branches.append(r[0] if r else None)
        tpos = [i for i, b in enumerate(branches) if b is not None and b.bl_idname == _TRANSPARENT_BSDF]
        if len(tpos) == 1 and len(branches) == 2:
            tp = tpos[0]
            sub = _analyze_surface(branches[1 - tp], depth + 1)
            sub.pop("transparent_only", None)    # 混ぜた結果の透明度はこの Mix で決まる
            sub.pop("holdout", None)
            sub.pop("glass", None)
            if bl == "ShaderNodeAddShader":
                # 足し算は混合比が無い。透明を混ぜている時点で半透明とみなす（安全側の近似）
                sub["alpha"] = _alpha_const(0.5)
                return sub
            fac = node.inputs.get("Fac")
            if fac is not None and not fac.is_linked:
                f = float(fac.default_value)
                w_t = (1.0 - f) if tp == 0 else f      # 透明側の重み
                sub["alpha"] = _alpha_const(max(0.0, min(1.0, 1.0 - w_t)))
            else:
                r = _resolve_link(fac) if fac is not None else None
                if r is None:
                    sub["alpha"] = _alpha_const(0.5)
                else:
                    fnode, fs = r
                    # Fac=1 側が透明(tp==1)なら アルファ = 1 - Fac、Fac=0 側が透明(tp==0)なら アルファ = Fac
                    invert = (tp == 1)
                    if fnode.bl_idname == "ShaderNodeTexImage" and fs.name == "Alpha" and not invert:
                        sub["alpha"] = {"kind": "IMAGE", "value": 1.0, "node": fnode, "socket": fs, "invert": False}
                    else:
                        sub["alpha"] = {"kind": "SOCKET", "value": 1.0, "node": fnode, "socket": fs, "invert": invert}
            return sub
        if len(tpos) == 2:
            res["alpha"] = _alpha_const(0.0)
            return res
        # 透明を混ぜない（不透明どうしの Mix/Add）。1つの色では表せない
        res["reasons"].append(T('the %s mixes multiple shaders') % _node_label(node))
        return res

    if bl == _TRANSPARENT_BSDF:
        res["alpha"] = _alpha_const(0.0)
        res["transparent_only"] = True
        return res

    if bl == "ShaderNodeHoldout":
        # 抜き(Holdout)。PMX には無いので透明で近似する
        res["alpha"] = _alpha_const(0.0)
        res["transparent_only"] = True
        res["holdout"] = True
        return res

    if bl in ("ShaderNodeBsdfGlass", "ShaderNodeBsdfRefraction"):
        # ガラス・屈折。PMX には屈折が無いので、色を使って半透明で近似する(Principled の Transmission と同じ考え方)
        res["color_input"] = node.inputs.get("Color")
        res["alpha"] = _alpha_const(GLASS_ALPHA)
        res["glass"] = True
        return res

    ci = node.inputs.get("Color")
    if ci is not None and any(o.type == "SHADER" for o in node.outputs):
        res["color_input"] = ci
        return res

    res["reasons"].append(T('the color comes from the %s (a node group or similar)') % _node_label(node))
    return res


def color_input_of(mat):
    """ベイクで放射に繋ぐ「色の入力ソケット」（Base Color / Color）を返す。無ければ None。"""
    nt = node_tree_of(mat)
    if nt is None:
        return None
    out = output_node(nt)
    if out is None or not out.inputs[0].is_linked:
        return None
    r = _resolve_link(out.inputs["Surface"])
    if r is None:
        return None
    sa = _analyze_surface(r[0])
    return sa["color_input"] if not sa["reasons"] else None


# ---------------------------------------------------------------------------
# 画像ノードの Vector（UV マップ / Mapping）をたどる
# ---------------------------------------------------------------------------

def _trace_vector(tex_node):
    """Image Texture の Vector 入力を調べる。
    戻り値: (ok, uv_name | None, mapping | None, reason)
    ok=False なら画像ノード単体では表せない（ベイクが必要）。"""
    vec = tex_node.inputs.get("Vector")
    if vec is None or not vec.is_linked:
        return True, None, None, ""
    r = _resolve_link(vec)
    if r is None:
        return True, None, None, ""
    node, fs = r
    mapping = None
    if node.bl_idname == "ShaderNodeMapping":
        mp = node
        if mp.vector_type not in ("POINT", "TEXTURE", "VECTOR"):
            return False, None, None, T("Unsupported Mapping node type (%s)") % mp.vector_type
        for nm in ("Location", "Rotation", "Scale"):
            s = mp.inputs.get(nm)
            if s is not None and s.is_linked:
                return False, None, None, T("Mapping node values are driven by another node")
        def _v(nm, default):
            s = mp.inputs.get(nm)
            return tuple(float(x) for x in s.default_value) if s is not None else default
        mapping = {
            "type": mp.vector_type,
            "loc": _v("Location", (0.0, 0.0, 0.0)),
            "rot": _v("Rotation", (0.0, 0.0, 0.0)),
            "scale": _v("Scale", (1.0, 1.0, 1.0)),
        }
        r2 = _resolve_link(mp.inputs.get("Vector"))
        if r2 is None:
            return True, None, mapping, ""
        node, fs = r2
    if node.bl_idname == "ShaderNodeUVMap":
        return True, (node.uv_map or None), mapping, ""
    if node.bl_idname == "ShaderNodeTexCoord":
        if fs.name == "UV":
            return True, None, mapping, ""
        return False, None, None, T("Texture coordinate '%s' is used (not UV)") % fs.name
    return False, None, None, T('the image placement is computed by the %s') % _node_label(node)


def apply_mapping(uv, m):
    """Mapping ノードの変換を UV(n,2) に反映して (n,2) を返す。"""
    from mathutils import Euler
    p = np.zeros((len(uv), 3), dtype=np.float64)
    p[:, :2] = uv
    loc = np.array(m["loc"], dtype=np.float64)
    sca = np.array(m["scale"], dtype=np.float64)
    R = np.array(Euler(m["rot"], "XYZ").to_matrix(), dtype=np.float64)
    t = m["type"]
    # 一部の環境の numpy(macOS の Accelerate)は、有限の値の行列積でも『無限大・0割り』の警告を出すことがある(結果は正しい)ので、警告は止める
    with np.errstate(all="ignore"):
        if t == "TEXTURE":
            safe = np.where(np.abs(sca) < 1e-8, 1e-8, sca)
            out = ((p - loc) @ R) / safe
        elif t == "VECTOR":
            out = (p * sca) @ R.T
        else:  # POINT
            out = (p * sca) @ R.T + loc
    return out[:, :2]


# ---------------------------------------------------------------------------
# PMX に無い性質(発光・金属)を使っているかの点検(レポートで知らせるため。色の決め方は変えない)
# ---------------------------------------------------------------------------

def _reachable_nodes(nt, start, depth=0, _guard=None):
    """start のノードから、入力側の接続をさかのぼって届くノードを (node, depth) で返す。
    ノードグループに当たったら、グループの出力側からさらに中へ入る(depth+1)。"""
    if _guard is None:
        _guard = set()
    out = []
    seen = set()
    stack = list(start)
    while stack:
        n = stack.pop()
        pid = n.as_pointer()
        if pid in seen:
            continue
        seen.add(pid)
        out.append((n, depth))
        for inp in n.inputs:
            for lk in inp.links:
                stack.append(lk.from_node)
        if n.bl_idname == "ShaderNodeGroup" and depth < 4:
            tree = getattr(n, "node_tree", None)
            if tree is not None and tree.as_pointer() not in _guard:
                inner = [g for g in tree.nodes if g.bl_idname == "NodeGroupOutput"]
                if inner:
                    out.extend(_reachable_nodes(tree, inner, depth + 1, _guard | {tree.as_pointer()}))
    return out


def _rgb_max(sock):
    try:
        return max(float(x) for x in sock.default_value[:3])
    except Exception:  # noqa: BLE001
        return 1.0


def scan_features(mat):
    """(発光あり, 金属あり, 金属がノードグループの中, Diffuse の色パスで暗くなる成分(金属・透過)あり)。材質の表面につながっているノードだけを見る。"""
    nt = node_tree_of(mat)
    if nt is None:
        return False, False, False, False
    out = output_node(nt)
    if out is None:
        return False, False, False, False
    emissive = metallic = in_group = dims = False
    for n, depth in _reachable_nodes(nt, [out]):
        bl = n.bl_idname
        if bl == "ShaderNodeEmission":
            st = n.inputs.get("Strength")
            col = n.inputs.get("Color")
            if (st is None or st.is_linked or float(st.default_value) > 0.0) and (col is None or col.is_linked or _rgb_max(col) > 0.01):
                emissive = True
        elif bl == "ShaderNodeBsdfPrincipled":
            es = n.inputs.get("Emission Strength")
            ec = n.inputs.get("Emission Color") or n.inputs.get("Emission")
            if es is not None and ec is not None and (es.is_linked or float(es.default_value) > 0.0) and (ec.is_linked or _rgb_max(ec) > 0.01):
                emissive = True
            mt = n.inputs.get("Metallic")
            if mt is not None and (mt.is_linked or float(mt.default_value) >= 0.5):
                metallic = True
                in_group = in_group or depth > 0
            for nm in ("Metallic", "Transmission Weight", "Transmission"):
                sk = n.inputs.get(nm)
                if sk is not None and (sk.is_linked or float(sk.default_value) > 0.01):
                    dims = True
        elif bl == "ShaderNodeBsdfGlossy":
            metallic = True
            in_group = in_group or depth > 0
    return emissive, metallic, in_group, dims


# ---------------------------------------------------------------------------
# 分類
# ---------------------------------------------------------------------------

class MatInfo:
    """材質1つ分の分類結果。"""

    def __init__(self, mat):
        self.mat = mat
        self.name = mat.name if mat is not None else None
        self.kind = KIND_FLAT
        self.image = None                  # SIMPLE_IMAGE の画像
        self.image_node = None
        self.uv_name = None                # 画像ノードが明示した UV マップ名（None = 既定）
        self.mapping = None                # Mapping ノードの変換
        self.extension = "REPEAT"
        self.flat_color = GRAY
        self.alpha_mode = ALPHA_OPAQUE
        self.alpha_value = 1.0
        self.alpha_own_image = False       # 画像自身のアルファを使う
        self.alpha_bake = None             # (出力ソケットの参照用情報) アルファのベイクが必要か
        self.alpha_spec = None
        self.double_sided = True
        self.reasons = []                  # COMPLEX になった理由
        self.notes = []
        self.transmission_alpha = False    # Transmission を半透明で近似した
        self.glass_alpha = False           # Glass/Refraction BSDF を半透明で近似した
        self.holdout = False               # Holdout(抜き)を透明にした
        self.volume_only = False           # 表面が無く、ボリューム(霧・光線)だけの材質。透明にした
        self.emissive = False              # 発光(Emission)を使っている(PMX には発光が無い。色だけ入る)
        self.metallic = False              # 金属(Metallic・Glossy)を使っている(PMX には金属感が無い)
        self.metal_in_group = False        # 金属が、ノードグループの中にある
        self.dims_diffuse = False          # 金属・透過の成分がある(Diffuse の色パスで焼くと、その分だけ色が暗くなる)

    @property
    def needs_alpha_bake(self):
        return self.alpha_bake is not None


def classify(mat):
    info = MatInfo(mat)
    if mat is None:
        info.kind = KIND_NONE
        return info
    try:
        info.emissive, info.metallic, info.metal_in_group, info.dims_diffuse = scan_features(mat)
    except Exception:  # noqa: BLE001
        pass   # 点検に失敗しても変換には影響しない(レポートの知らせが出ないだけ)
    info.double_sided = not bool(getattr(mat, "use_backface_culling", False))
    nt = node_tree_of(mat)
    dc = tuple(mat.diffuse_color)
    if nt is None:
        info.flat_color = tuple(dc[:3])
        a = float(dc[3]) if len(dc) > 3 else 1.0
        if a < 0.999:
            info.alpha_mode, info.alpha_value = ALPHA_VALUE, a
        return info

    out = output_node(nt)
    if out is not None and not out.inputs["Surface"].is_linked:
        vol = out.inputs.get("Volume")
        if vol is not None and vol.is_linked:
            # ボリューム(霧・光線の箱)だけの材質。PMX では表せないので、不透明な塊にならないよう透明にする
            info.flat_color = tuple(dc[:3])
            info.alpha_mode, info.alpha_value = ALPHA_VALUE, 0.0
            info.volume_only = True
            return info
    if out is None or not out.inputs["Surface"].is_linked:
        info.flat_color = tuple(dc[:3])
        return info
    r = _resolve_link(out.inputs["Surface"])
    if r is None:
        info.flat_color = tuple(dc[:3])
        return info
    sa = _analyze_surface(r[0])
    if sa.get("transparent_only") and not sa["reasons"]:
        # Transparent BSDF / Holdout だけの材質: 色は無いので単色、完全に透明
        info.flat_color = tuple(dc[:3])
        info.alpha_mode, info.alpha_value = ALPHA_VALUE, 0.0
        info.holdout = bool(sa.get("holdout"))
        return info
    info.glass_alpha = bool(sa.get("glass"))

    # ---- 色 ----
    if sa["reasons"] or sa["color_input"] is None:
        info.kind = KIND_COMPLEX
        info.reasons.extend(sa["reasons"] or [T("Color input not found")])
    else:
        ci = sa["color_input"]
        cr = _resolve_link(ci)
        if not ci.is_linked or cr is None:
            info.flat_color = tuple(float(x) for x in ci.default_value[:3])
        else:
            node, fs = cr
            if node.bl_idname == "ShaderNodeRGB":
                info.flat_color = tuple(float(x) for x in node.outputs[0].default_value[:3])
            elif node.bl_idname == "ShaderNodeTexImage":
                info.image_node = node
                info.image = node.image
                why = None
                if fs.name != "Color":
                    why = T("The '%s' output of an image is used as the color") % fs.name
                elif node.image is not None and node.image.source in ("MOVIE", "SEQUENCE", "TILED", "VIEWER"):
                    why = T("This image type (%s) cannot be written as a single image") % node.image.source
                elif getattr(node, "projection", "FLAT") != "FLAT":
                    why = T("The image projection (%s) is not FLAT") % node.projection
                else:
                    ok, uvn, mapping, vwhy = _trace_vector(node)
                    if not ok:
                        why = vwhy
                    else:
                        info.uv_name = uvn
                        info.mapping = mapping
                        info.extension = getattr(node, "extension", "REPEAT")
                if why:
                    info.kind = KIND_COMPLEX
                    info.reasons.append(why)
                else:
                    info.kind = KIND_SIMPLE
            else:
                info.kind = KIND_COMPLEX
                info.reasons.append(T('the color comes from the %s') % _node_label(node))

    # ---- 発光(Principled の Emission) ----
    # 発光色が付いている単色の材質(ネオン・ランプ・照明パネル等)は、PMXに発光が無いので発光色を色として使う。
    #   ・ベース色がほぼ黒のとき(ベース色は見えていない)
    #   ・発光が強いとき(強さ×発光色が 1 以上 = 発光だけで画面が白く飛ぶ。ベース色より発光の見た目が勝つ)
    if info.kind == KIND_FLAT and sa["node"] is not None and sa["node"].bl_idname == "ShaderNodeBsdfPrincipled":
        pn = sa["node"]
        ec = pn.inputs.get("Emission Color") or pn.inputs.get("Emission")
        es = pn.inputs.get("Emission Strength")
        if ec is not None and not ec.is_linked and (es is None or (not es.is_linked and es.default_value > 0.0)):
            e = tuple(float(x) for x in ec.default_value[:3])
            strength = float(es.default_value) if es is not None else 1.0
            if max(e) > 0.05 and (max(info.flat_color) < 0.15 or strength * max(e) >= 1.0):
                info.flat_color = e
                info.notes.append("発光色を色として使用")  # noqa: i18n

    # ---- アルファ ----
    al = sa["alpha"]
    info.alpha_spec = al
    if al["kind"] == "VALUE":
        v = float(al["value"])
        if v < 0.999:
            info.alpha_mode, info.alpha_value = ALPHA_VALUE, v
        elif sa["transmission"] >= 0.5:
            info.alpha_mode = ALPHA_VALUE
            info.alpha_value = max(0.15, 1.0 - 0.7 * sa["transmission"])
            info.transmission_alpha = True
    else:
        own = (
            al["kind"] == "IMAGE"
            and info.kind == KIND_SIMPLE
            and al["node"] is not None
            and (al["node"] == info.image_node or (al["node"].image is not None and al["node"].image == info.image))
            and not al["invert"]
        )
        if own:
            info.alpha_mode = ALPHA_IMAGE
            info.alpha_own_image = True
        else:
            # 別のマスク画像・計算で作ったアルファ → ベイクが必要
            info.alpha_mode = ALPHA_IMAGE
            info.alpha_bake = al
            if info.kind != KIND_COMPLEX:
                info.kind = KIND_COMPLEX
            info.reasons.append(T("Transparency comes from something other than the image alpha (another image or a calculation)"))
    return info


_info_cache = {}


def info_for(mat):
    """classify のキャッシュ付き。変換1回の間は材質のノードは変わらない前提。"""
    key = mat.as_pointer() if mat is not None else 0
    inf = _info_cache.get(key)
    if inf is None:
        inf = classify(mat)
        _info_cache[key] = inf
    return inf


def clear_cache():
    _info_cache.clear()


def refresh_info(mat):
    _info_cache.pop(mat.as_pointer() if mat is not None else 0, None)
    return info_for(mat)


# ---------------------------------------------------------------------------
# PMX 材質の「型」
# ---------------------------------------------------------------------------

def _srgb(c):
    c = max(0.0, float(c))
    return 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055


class Variant:
    def __init__(self, key):
        self.key = key
        self.name = ""
        self.source_material = None
        self.kind = KIND_FLAT
        self.texture_rel = None        # "textures/x.png"
        self.texture_source = ""
        self.baked = False
        self.alpha_mode = ALPHA_OPAQUE
        self.alpha_value = 1.0
        self.draw_class = DRAW_OPAQUE
        self.diffuse = GRAY
        self.double_sided = True
        self.uv_name = None            # None = UV を使わない（ゼロ）/ 'DEFAULT' = ジオメトリの既定UV
        self.mapping = None
        self.extension = "REPEAT"
        self.memo = ""


class Resolver:
    """(ジオメトリ, スロット) → Variant。ベイクと画像の書き出しもここで行う。"""

    def __init__(self, context, opts, notes, exporter, plan_mode=False):
        self.context = context
        self.opts = opts
        self.notes = notes
        self.exporter = exporter
        self.plan_mode = plan_mode
        self._variants = {}       # variant key -> Variant
        self._slot_cache = {}     # (geom key, slot) -> (Variant, uv_name)
        self._bake_results = {}   # (geom key, slot) -> BakeResult
        self._warned = set()
        self._users = {}          # 材質のポインタ -> その材質を使っているオブジェクト名（レポートで「どれを直すか」を示すため）
        self.stats = {"baked": 0, "bake_failed": 0}
        self._noncolor = {}       # 色に使っている画像の色空間が Non-Color になっている材質名 -> 画像名(Blender では明るく描かれ、MMD では暗く見える)
        self._none_users = []     # 材質が1つも付いていない面を持つオブジェクト名(MMD では灰色になる)
        self._emissive = {}       # 発光を使っている材質名(PMX に無い性質。レポートで1回にまとめて知らせる)
        self._metal = {}          # 金属を使っている材質名 -> ノードグループの中か

    # -- 準備（ベイク） -------------------------------------------------------

    def prepare(self, geoms):
        """COMPLEX 材質を、ジオメトリごとにまとめてベイクする。"""
        from . import bake
        for g in geoms:
            for slot in g.used_slots():
                m = g.material_of(slot)
                if m is not None:
                    users = self._users.setdefault(m.as_pointer(), [])
                    if g.owner not in users:
                        users.append(g.owner)
        if not self.opts.bake:
            return
        todo = []
        for g in geoms:
            targets = []
            for slot in g.used_slots():
                mat = g.material_of(slot)
                if mat is None:
                    continue
                inf = info_for(mat)
                if inf.kind == KIND_COMPLEX:
                    targets.append((slot, inf))
            if targets:
                todo.append((g, targets))
        n = len(todo)
        if self.plan_mode or n == 0:
            for i in range(n):
                self.notes.progress(30 + 40 * i / max(1, n), T("Baking materials (%d/%d)") % (i + 1, n))
            return
        import contextlib
        import os
        import time
        try:
            budget = float(os.environ.get("S2P_BAKE_BUDGET_SEC", bake.BAKE_BUDGET_SEC))
        except ValueError:
            budget = bake.BAKE_BUDGET_SEC
        t0 = time.time()
        skipped = []
        auto_up = []      # 自動で画像を大きくした (オブジェクト名, 材質名, px, 幅m)
        coarse = []       # 上限でも粗い (オブジェクト名, 材質名, px, 幅m)
        detail_cm = float(getattr(self.opts, "bake_detail_cm", 0.0) or 0.0)
        # 光と影を焼く(--bake-lighting)ときは光源が要るので、ほかのオブジェクトを外さない
        iso = contextlib.nullcontext() if self.opts.bake_lighting else bake.isolated_scene(self.context)
        with iso:
            for i, (g, targets) in enumerate(todo):
                self.notes.progress(30 + 40 * i / max(1, n), T("Baking materials (%d/%d)") % (i + 1, n))
                if time.time() - t0 > budget:
                    # 上限を超えた: 残りは単色にして先へ進む（まとめて1件、下で報告する）
                    for slot, inf in targets:
                        br = bake.BakeResult()
                        br.message = bake.BUDGET_MESSAGE
                        self._bake_results[(g.key, slot)] = br
                        self.stats["bake_failed"] += 1
                        skipped.append((g.name, inf.mat.name))
                    continue
                res = bake.bake_geometry(self.context, g, targets, self.opts, self.exporter, self.notes)
                inf_by_slot = dict(targets)
                for slot, br in res.items():
                    self._bake_results[(g.key, slot)] = br
                    if br.ok:
                        self.stats["baked"] += 1
                        mname = inf_by_slot[slot].mat.name if slot in inf_by_slot else "?"
                        item = (g.name, mname, int(br.size), float(br.extent_m))
                        if br.size and br.base_size and br.size > br.base_size and item not in auto_up:
                            auto_up.append(item)
                        if detail_cm > 0 and br.size and br.extent_m * 100.0 / br.size > 2.0 * detail_cm and item not in coarse:
                            coarse.append(item)
                    else:
                        self.stats["bake_failed"] += 1
        if auto_up:
            from .options import MAX_BAKE_SIZE
            items = [T("'%s' material '%s' → %dpx (%.0fm wide)") % (gn, mn, px, ext) for gn, mn, px, ext in auto_up]
            self.notes.fixed(
                T("Bake images were enlarged automatically so that patterns on large objects do not look blurry (target 1px ≈ "
                    "%.1fcm, max %dpx): %s%s. You can change the detail in the sidebar (N key) under 'Stage→PMX' → 'Advanced "
                    "settings' → 'Bake detail (cm/px)' (command line: --bake-detail; 0 turns automatic sizing off)")
                % (detail_cm, MAX_BAKE_SIZE, T(", ").join(items[:6]), T(" and %d more items") % (len(items) - 6) if len(items) > 6 else ""))
            if len(items) > 6:
                self.notes.detail(T("Materials whose bake images were enlarged automatically"), items)
        if coarse:
            from .options import MAX_BAKE_SIZE
            items = [T("'%s' material '%s' (%.0fm wide → 1px ≈ %.1fcm)") % (gn, mn, ext, ext * 100.0 / px) for gn, mn, px, ext in coarse]
            self.notes.warn(
                T("These objects are very large. Even with bake images at the maximum %dpx, 1px is coarser than %.1fcm, so "
                    "patterns may look blurry up close in MMD: %s%s. How to fix: (1) split the object into several objects (each "
                    "gets its own image), or (2) use an Image Texture for the pattern and repeat (tile) it (the image is copied as "
                    "is, without baking)")
                % (MAX_BAKE_SIZE, 2.0 * detail_cm, T(", ").join(items[:6]), T(" and %d more items") % (len(items) - 6) if len(items) > 6 else ""))
            if len(items) > 6:
                self.notes.detail(T("Objects whose patterns are coarse even at the maximum size"), items)
        if skipped:
            mats = sorted({m for _g, m in skipped})
            if len(mats) > 8:
                self.notes.detail(T("Materials written as plain colors because the bake time limit was exceeded"), mats)
            self.notes.need_manual(
                T("There were too many materials to bake and the time limit (%s) was exceeded, so the remaining %d (object × "
                    "material) were written as plain colors (materials: %s%s).\n"
                    "  How to fix: (1) open the \"Stage→PMX\" tab in the sidebar (N key) → 'Advanced settings' → lower 'Bake image "
                    "size (px)' to e.g. 256, set 'Bake detail (cm/px)' to 0, and convert again (large objects get larger images "
                    "automatically, so the size does not drop unless detail is also 0; this greatly reduces the time per image. "
                    "Command line: --bake-size 256 --bake-detail 0). (2) Recreate identical-looking objects as linked duplicates "
                    "(select the object and press Alt+D) so that they share a mesh (the same shape is baked only once). (3) Use a "
                    "single image (Image Texture) for the pattern instead of a procedural one (images need no baking).")
                % ((T("%d min") % round(budget / 60.0)) if budget >= 90 else (T("%d sec") % int(budget)), len(skipped), T(", ").join(mats[:8]), T(" and %d more kinds") % (len(mats) - 8) if len(mats) > 8 else "")
            )

    # -- 引く ---------------------------------------------------------------

    def get(self, geom, slot):
        """戻り値: (Variant, uv_layer_name | None)。uv_layer_name None は UV を使わない。"""
        k = (geom.key, slot)
        hit = self._slot_cache.get(k)
        if hit is not None:
            return hit
        mat = geom.material_of(slot)
        res = self._make(geom, slot, mat)
        self._slot_cache[k] = res
        return res

    def _warn_once(self, key, msg, plan=None):
        if key not in self._warned:
            self._warned.add(key)
            self.notes.warn(msg, plan=plan)

    def _base_variant(self, key, mat, inf):
        v = Variant(key)
        v.source_material = mat.name if mat is not None else None
        v.name = mat.name if mat is not None else NONE_MATERIAL_NAME
        v.kind = inf.kind
        v.double_sided = inf.double_sided if mat is not None else True
        v.alpha_mode = inf.alpha_mode
        v.alpha_value = inf.alpha_value if inf.alpha_mode == ALPHA_VALUE else 1.0
        if mat is not None:
            if inf.emissive:
                self._emissive.setdefault(mat.name, True)
            if inf.metallic:
                self._metal[mat.name] = bool(inf.metal_in_group) or self._metal.get(mat.name, False)
        if "発光色を色として使用" in inf.notes:  # noqa: i18n
            self.notes.fixed(
                T("Material '%s' uses Emission. PMX has no emission, so the emission color was used as the material color") % v.name,
                T("Material '%s' uses Emission. PMX has no emission, so the emission color will be used as the material color") % v.name,
            )
        if inf.transmission_alpha:
            self.notes.fixed(
                T("Material '%s' uses Transmission (see-through glass). PMX does not support it, so it was approximated as "
                    "semi-transparent (opacity %d%%)") % (v.name, round(inf.alpha_value * 100)),
                T("Material '%s' uses Transmission (see-through glass). PMX does not support it, so it will be approximated as "
                    "semi-transparent (opacity %d%%)") % (v.name, round(inf.alpha_value * 100)),
            )
        if inf.glass_alpha:
            self.notes.fixed(
                T("Material '%s' is glass (Glass BSDF, etc.). PMX has no refraction, so it was approximated as semi-transparent "
                    "(opacity %d%%)") % (v.name, round(GLASS_ALPHA * 100)),
                T("Material '%s' is glass (Glass BSDF, etc.). PMX has no refraction, so it will be approximated as "
                    "semi-transparent (opacity %d%%)") % (v.name, round(GLASS_ALPHA * 100)),
            )
        if inf.holdout:
            self.notes.warn(
                T("Material '%s' is a Holdout. PMX does not support it, so it was written as transparent.") % v.name,
                plan=T("Material '%s' is a Holdout. PMX does not support it, so it will be written as transparent.") % v.name,
            )
        if inf.volume_only:
            self.notes.warn(
                T("Material '%s' consists only of a volume (fog or light-beam box). PMX cannot represent it, so it was written "
                    "as transparent to avoid an opaque block.") % v.name,
                plan=T("Material '%s' consists only of a volume (fog or light-beam box). PMX cannot represent it, so it will be "
                    "written as transparent.") % v.name,
            )
        return v

    def report_features(self):
        """PMX に無い性質(発光・金属)を使っている材質を、レポートの『確認してほしいこと』に1件でまとめて知らせる。"""
        def names(lst):
            return T(", ").join(lst[:8]) + (T(" and %d more kinds") % (len(lst) - 8) if len(lst) > 8 else "")
        em, me = list(self._emissive), list(self._metal)
        if len(em) > 8:
            self.notes.detail(T("Glowing materials (emission)"), em)
        if len(me) > 8:
            self.notes.detail(T("Metallic and mirror-like materials"), me)
        if em or me:
            lines = []
            if em:
                lines.append(T('Glowing materials (emission) (%d): %s') % (len(em), names(em)))
            if me:
                lines.append(T('Metallic and mirror-like materials (%d): %s') % (len(me), names(me)))
            self.notes.warn(
                T("PMX has neither emission nor a metallic look, so only the color of the following materials is kept; glow and "
                    "metallic shine are not reproduced (in MMD they look like ordinary colored surfaces).\n")
                + "\n".join("  " + x for x in lines) + T("\n"
                    "  To make them glow, use an effect (MME) such as AutoLuminous in MMD, or brighten the material's ambient "
                    "color in PMXEditor.")
            )
        nc = list(self._noncolor.items())
        if nc:
            self.notes.warn(
                T("Some materials use color images whose color space is 'Non-Color' (%s). Blender draws Non-Color images "
                    "brighter, using the raw values, but MMD treats images as ordinary colors, so they look darker in MMD than in "
                    "Blender. How to fix: in the Image Texture node, set the image's Color Space to 'sRGB' and convert again (you "
                    "can also check the look in Blender).\n"
                    "  Materials and images: %s")
                % (T(", ").join(n for n, _i in nc[:8]) + (T(" and %d more kinds") % (len(nc) - 8) if len(nc) > 8 else ""),
                   T(", ").join(T("'%s' (image '%s')") % (n, i) for n, i in nc[:8]) + (T(" and %d more kinds") % (len(nc) - 8) if len(nc) > 8 else ""))
            )
            if len(nc) > 8:
                self.notes.detail(T("Materials whose color image is Non-Color"), [n for n, _i in nc])
        if self._none_users:
            nu = list(self._none_users)
            self.notes.warn(
                T("Some objects have faces with no material (%d: %s%s). These faces are gray in PMX (Blender also draws them in "
                    "its default gray). To give them a color, assign a material to the object in Blender. Shapes made with "
                    "Geometry Nodes (especially in Blender 4.2) may not inherit the material of the original object; in that case "
                    "add a 'Set Material' node and choose the material")
                % (len(nu), T(", ").join(nu[:8]), T(" and %d more objects") % (len(nu) - 8) if len(nu) > 8 else "")
            )
            if len(nu) > 8:
                self.notes.detail(T("Objects with faces that have no material"), nu)
        grp = [n for n, g in self._metal.items() if g]
        if grp:
            self.notes.warn(
                T("Materials with Metallic inside a node group (%s) may be baked darker than the original. If this bothers you, "
                    "set the material's Base Color to a single image or a plain color") % names(grp)
            )

    def _flat_color(self, rgb):
        if self.opts.flat_srgb:
            return tuple(_srgb(c) for c in rgb[:3])
        return tuple(float(c) for c in rgb[:3])

    def _finish(self, v):
        if v.alpha_mode == ALPHA_IMAGE:
            v.draw_class = DRAW_IMAGE_ALPHA
        elif v.alpha_mode == ALPHA_VALUE and v.alpha_value < 0.999:
            v.draw_class = DRAW_TRANSLUCENT
        else:
            v.draw_class = DRAW_OPAQUE
        return v

    def _make(self, geom, slot, mat):
        inf = info_for(mat)
        mid = mat.as_pointer() if mat is not None else 0

        if inf.kind == KIND_NONE:
            if geom.owner not in self._none_users:
                self._none_users.append(geom.owner)
            key = ("NONE",)
            v = self._variants.get(key)
            if v is None:
                v = self._base_variant(key, None, inf)
                v.diffuse = GRAY
                v.memo = T("No material")
                self._variants[key] = self._finish(v)
            return v, None

        if inf.kind == KIND_FLAT:
            key = (mid, "F")
            v = self._variants.get(key)
            if v is None:
                v = self._base_variant(key, mat, inf)
                v.diffuse = self._flat_color(inf.flat_color)
                self._variants[key] = self._finish(v)
            return v, None

        if inf.kind == KIND_SIMPLE:
            return self._make_simple(geom, slot, mat, inf, mid)
        return self._make_complex(geom, slot, mat, inf, mid)

    # -- SIMPLE_IMAGE ----------------------------------------------------------

    def _make_simple(self, geom, slot, mat, inf, mid):
        key = (mid, "S")
        v = self._variants.get(key)
        if v is None:
            v = self._base_variant(key, mat, inf)
            img = inf.image
            ok = False
            if img is None:
                self.notes.need_manual(
                    T("The Image Texture node of material '%s' has no image (used by: %s). It is written as a plain color (gray) for "
                        "now.\n"
                        "  How to fix: (1) click the object to select it → (2) switch to the 'Shading' tab at the top of the window → "
                        "(3) find the 'Image Texture' box in the node editor below and choose an image with the 'Open' button → (4) "
                        "save the .blend and convert again.") % (v.name, self._users_text(mat))
                )
            else:
                try:
                    if img.colorspace_settings.name == "Non-Color" and v.name not in self._noncolor:
                        self._noncolor[v.name] = img.name
                except Exception:  # noqa: BLE001
                    pass
                uses_alpha = bool(inf.alpha_own_image) and getattr(img, "alpha_mode", "") != "NONE"
                res = self.exporter.export(img, use_alpha=uses_alpha)
                if res.status == "ok" and res.rel:
                    ok = True
                    v.texture_rel = res.rel
                    v.texture_source = res.source
                    v.diffuse = (1.0, 1.0, 1.0)
                    v.uv_name = "DEFAULT" if inf.uv_name is None else inf.uv_name
                    v.mapping = inf.mapping
                    v.extension = inf.extension
                    if inf.alpha_own_image:
                        # 画像にアルファが無い、またはアルファを無視する設定なら不透明のまま
                        if res.has_alpha is False or not uses_alpha:
                            v.alpha_mode = ALPHA_OPAQUE
                else:
                    searched = T(", ").join(self._searched_places())
                    if res.status == "missing":
                        self.notes.need_manual(
                            T("The image for material '%s', file '%s', was not found (used by: %s). It is written as a plain color (gray) "
                                "for now.\n"
                                "  Original location recorded in the .blend: %s\n"
                                "  Folders searched automatically: %s\n"
                                "  How to fix:\n"
                                "  (1) Put the image file in the same folder as the .blend (or below it) and click 'Convert to PMX' again (it "
                                "is found automatically)\n"
                                "  (2) If the file has only moved, use the Blender menu File > External Data > Find Missing Files, choose the "
                                "folder that contains the image → save the .blend → convert again\n"
                                "  (3) If that does not work, open the 'Shading' tab → click the object in the upper view → choose the image "
                                "again in the 'Image Texture' box in the node editor below → save → convert") % (v.name, split_name(res.source) or img.name, self._users_text(mat), res.source, searched)
                        )
                    elif res.io_error:
                        self.notes.need_manual(
                            T("Could not write the image of material '%s', '%s', to the output folder (%s). It is written as a plain color "
                                "(gray) for now.\n"
                                "  How to fix: fix the output folder (free space, permissions, sync software) and convert again.")
                            % (v.name, img.name, res.message or res.status)
                        )
                    else:
                        self.notes.need_manual(
                            T("Could not write the image of material '%s', '%s' (%s). It is written as a plain color (gray) for now.\n"
                                "  How to fix: save the image again as PNG or JPEG, set it in the Image Texture node, and convert again.")
                            % (v.name, img.name, res.message or res.status)
                        )
            if not ok:
                v.diffuse = GRAY
                v.texture_rel = None
                v.uv_name = None
                if v.alpha_mode == ALPHA_IMAGE:
                    v.alpha_mode = ALPHA_OPAQUE
            self._variants[key] = self._finish(v)
        # UV 名の解決（ジオメトリごと）
        uvn = v.uv_name
        if uvn == "DEFAULT":
            uvn = geom.uv_default
            if uvn is None:
                self._warn_once(("nouv", geom.key), T("'%s' has no UV map. The image placement cannot be determined, so it will look close to a plain color.\n"
                    "How to fix: select the object → in the 3D view press Tab (Edit Mode) → A (select all) → U → choose 'Smart UV "
                    "Project' → press Tab to go back → save the .blend and convert again.") % geom.name)
        elif uvn is not None and uvn not in geom.uv:
            self._warn_once(
                ("uvmiss", geom.key, uvn),
                T("The image of material '%s' specifies UV map '%s', but '%s' has no such UV map. The first UV map was used.") % (v.name, uvn, geom.name),
                plan=T("The image of material '%s' specifies UV map '%s', but '%s' has no such UV map. The first UV map will be used.") % (v.name, uvn, geom.name),
            )
            uvn = geom.uv_default
        if v.uv_name not in (None, "DEFAULT") and uvn is not None and uvn == v.uv_name and uvn != geom.uv_default:
            self.notes.fixed(
                T("Material '%s' was set to use UV map '%s'. The values of that map were written as the PMX UVs (no need to swap "
                    "UV maps)") % (v.name, uvn),
                T("Material '%s' is set to use UV map '%s'. The values of that map will be written as the PMX UVs") % (v.name, uvn),
            )
        if v.mapping is not None:
            m = v.mapping
            self.notes.fixed(
                T("The Mapping node of material '%s' (location %s, rotation %s, scale %s) was applied to the UVs (tiling is also "
                    "reproduced)") % (v.name, _fmt3(m["loc"]), _fmt3(m["rot"]), _fmt3(m["scale"])),
                T("The Mapping node of material '%s' (location %s, rotation %s, scale %s) will be applied to the UVs (tiling is "
                    "also reproduced)") % (v.name, _fmt3(m["loc"]), _fmt3(m["rot"]), _fmt3(m["scale"])),
            )
        return v, uvn

    def _users_text(self, mat):
        names = self._users.get(mat.as_pointer() if mat is not None else 0, [])
        if not names:
            return T("unknown")
        if len(names) > 3 and mat is not None:
            self.notes.detail(T("Objects using material '%s'") % mat.name, names)
        return T(", ").join(names[:3]) + (T(" and %d more objects") % (len(names) - 3) if len(names) > 3 else "")

    def _searched_places(self):
        base = self.opts.source_blend or bpy.data.filepath
        if not base:
            return [T("(cannot search because the .blend has not been saved)")]
        import os
        d = os.path.dirname(os.path.abspath(base))
        return [d + T(" (up to 3 levels below)"), os.path.dirname(d) + T(" (the parent folder and one level below it)")]

    # -- COMPLEX -----------------------------------------------------------------

    def _make_complex(self, geom, slot, mat, inf, mid):
        from . import bake   # bake.py は materials.py を読み込むので、ここで遅らせて読む
        br = self._bake_results.get((geom.key, slot))
        # ベイクした画像は形(UV)ごとに別物。単色に落とすとき(ベイクしない・失敗・時間切れ)は材質ごとに1つにまとめる
        baked_per_geom = (self.plan_mode and self.opts.bake) or (br is not None and br.ok)
        key = (mid, "C", geom.key) if baked_per_geom else (mid, "CF")
        v = self._variants.get(key)
        why = " / ".join(inf.reasons) if inf.reasons else T("a setup that cannot be represented by a single image")
        if v is not None:
            return v, (br.uv_name if (br and br.ok) else None)

        v = self._base_variant(key, mat, inf)
        uvn = None
        if self.plan_mode and self.opts.bake:
            v.baked = True
            # 「チェックだけ」でも、変換したときと同じテクスチャ数になるよう、予定の名前を確保しておく
            v.texture_rel, _ = self.exporter.reserve("%s_%s_baked" % (geom.name, mat.name), ".png")
            v.texture_source = T("(bake planned)")
            v.diffuse = (1.0, 1.0, 1.0)
            if inf.alpha_mode == ALPHA_IMAGE:
                v.alpha_mode = ALPHA_IMAGE
            self.notes.fixed(
                T("Material '%s' cannot be represented by a single image, so it was baked (%s)") % (v.name, why),
                T("Material '%s' cannot be represented by a single image, so it will be baked into an image (%s)") % (v.name, why),
            )
        elif br is not None and br.ok:
            v.baked = True
            v.texture_rel = br.rel
            v.texture_source = T("(baked)")
            v.diffuse = (1.0, 1.0, 1.0)
            v.uv_name = br.uv_name
            uvn = br.uv_name
            if br.has_alpha:
                v.alpha_mode = ALPHA_IMAGE
            self.notes.fixed(
                T("Material '%s' cannot be represented by a single image (%s), so it was baked to a %d×%d image (lighting and "
                    "shadows are not included)") % (v.name, why, int(br.size or self.opts.bake_size), int(br.size or self.opts.bake_size)),
                T("Material '%s' cannot be represented by a single image (%s), so it will be baked into an image") % (v.name, why),
            )
            if br.uv_created:
                self.notes.fixed(
                    T("'%s' had no UVs, or its UVs were outside 0 to 1 or overlapping, so UVs for baking were created automatically "
                        "(Smart UV Project)") % geom.name,
                    T("'%s' has no UVs, or its UVs are outside 0 to 1 or overlapping, so UVs for baking will be created "
                        "automatically (Smart UV Project)") % geom.name,
                )
        else:
            # ベイクしない・できなかった → 単色
            v.diffuse = self._flat_color(self._fallback_color(mat, inf))
            v.alpha_mode = ALPHA_VALUE if inf.alpha_mode == ALPHA_VALUE else ALPHA_OPAQUE
            if not self.opts.bake:
                self.notes.warn(
                    T("Material '%s' cannot be represented by a single image (%s). 'Bake materials' is off, so it was written as a "
                        "plain color (gray). If you need the pattern, open the \"Stage→PMX\" tab in the sidebar (N key), turn on 'Bake "
                        "materials' under 'Advanced settings', and convert again") % (v.name, why),
                    plan=T("Material '%s' cannot be represented by a single image (%s). 'Bake materials' is off, so it will be written as "
                        "a plain color (gray). If you need the pattern, open the \"Stage→PMX\" tab in the sidebar (N key), turn on 'Bake "
                        "materials' under 'Advanced settings', and convert again") % (v.name, why),
                )
            elif br is not None and br.message == bake.BUDGET_MESSAGE:
                pass   # 時間切れの分は prepare が1件にまとめて報告済み
            else:
                reason = br.message if br is not None else T("Baking was not run")
                self.notes.need_manual(
                    T("Baking material '%s' (cannot be represented by a single image: %s) failed, so it is written as a plain color "
                        "(gray) (%s).\n"
                        "  How to fix: (1) select the object, and in the Material tab (red ball) of the Properties editor, set 'Base "
                        "Color' under 'Surface' to a single image (or a plain color) → (2) save the .blend and convert again.") % (v.name, why, reason)
                )
        self._variants[key] = self._finish(v)
        return v, uvn

    @staticmethod
    def _fallback_color(mat, inf):
        ci = color_input_of(mat)
        if ci is not None:
            try:
                return tuple(float(x) for x in ci.default_value[:3])
            except Exception:  # noqa: BLE001
                pass
        return GRAY


def _fmt3(t):
    return "(%s)" % ", ".join(("%g" % round(x, 3)) for x in t)
