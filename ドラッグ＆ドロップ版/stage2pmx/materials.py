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
NONE_MATERIAL_NAME = "(材質なし)"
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


# ノードの名前(英語の表示名)を、初心者に意味が通る日本語つきの名前にする
_NODE_JA = {
    "Group": "ノードグループ(Group)",
    "Mix": "色のミックス(Mix)",
    "Mix Shader": "シェーダーのミックス(Mix Shader)",
    "Add Shader": "シェーダーの足し算(Add Shader)",
    "Color Attribute": "頂点カラー(Color Attribute)",
    "Color Ramp": "カラーランプ(Color Ramp)",
    "Noise Texture": "ノイズ模様(Noise Texture)",
    "Voronoi Texture": "ボロノイ模様(Voronoi Texture)",
    "Checker Texture": "市松模様(Checker Texture)",
    "Brick Texture": "レンガ模様(Brick Texture)",
    "Gradient Texture": "グラデーション(Gradient Texture)",
    "Wave Texture": "波模様(Wave Texture)",
    "Magic Texture": "マジック模様(Magic Texture)",
    "Gabor Texture": "ガボール模様(Gabor Texture)",
    "Image Texture": "画像(Image Texture)",
    "Texture Coordinate": "テクスチャ座標(Texture Coordinate)",
    "Attribute": "アトリビュート(Attribute)",
    "Hue/Saturation/Value": "色相・彩度・明度(Hue/Saturation/Value)",
    "Invert Color": "色の反転(Invert Color)",
    "Bright/Contrast": "明るさ・コントラスト(Bright/Contrast)",
    "Math": "計算(Math)",
    "Separate Color": "色の分解(Separate Color)",
    "Combine Color": "色の合成(Combine Color)",
}


def _node_label(node):
    try:
        label = node.bl_label or node.bl_idname
    except Exception:  # noqa: BLE001
        label = node.bl_idname
    return _NODE_JA.get(label, label)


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
        res["reasons"].append("表面シェーダーが見つかりません")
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
        res["reasons"].append("%s で複数のシェーダーを混ぜています" % _node_label(node))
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

    res["reasons"].append("%s（ノードグループ等）で色を作っています" % _node_label(node))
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
            return False, None, None, "Mapping ノードの種類(%s)に対応していません" % mp.vector_type
        for nm in ("Location", "Rotation", "Scale"):
            s = mp.inputs.get(nm)
            if s is not None and s.is_linked:
                return False, None, None, "Mapping ノードの値が別のノードで動かされています"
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
        return False, None, None, "テクスチャ座標に『%s』を使っています(UVではありません)" % fs.name
    return False, None, None, "画像の貼り付け位置を %s で作っています" % _node_label(node)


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
        info.reasons.extend(sa["reasons"] or ["色の入力が見つかりません"])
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
                    why = "画像の『%s』出力を色に使っています" % fs.name
                elif node.image is not None and node.image.source in ("MOVIE", "SEQUENCE", "TILED", "VIEWER"):
                    why = "画像の種類(%s)は画像1枚にできません" % node.image.source
                elif getattr(node, "projection", "FLAT") != "FLAT":
                    why = "画像の投影方法(%s)がFLATではありません" % node.projection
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
                info.reasons.append("色を %s で作っています" % _node_label(node))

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
                info.notes.append("発光色を色として使用")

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
            info.reasons.append("透明度を画像のアルファ以外（別の画像や計算）で決めています")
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
                self.notes.progress(30 + 40 * i / max(1, n), "模様を画像にしています(%d/%d)" % (i + 1, n))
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
                self.notes.progress(30 + 40 * i / max(1, n), "模様を画像にしています(%d/%d)" % (i + 1, n))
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
            items = ["『%s』の材質『%s』→ %dpx(幅 %.0fm)" % (gn, mn, px, ext) for gn, mn, px, ext in auto_up]
            self.notes.fixed(
                "大きいオブジェクトの模様がぼやけないよう、ベイク画像を自動で大きくしました(目安 1px ≈ %.1fcm、上限 %dpx): %s%s。"
                "細かさはサイドバー(Nキー)の『Stage→PMX』→『詳細設定』→『ベイクの細かさ(cm/px)』で変えられます(コマンドラインでは --bake-detail。0 で自動調整なし)"
                % (detail_cm, MAX_BAKE_SIZE, "、".join(items[:6]), " ほか%d件" % (len(items) - 6) if len(items) > 6 else ""))
            if len(items) > 6:
                self.notes.detail("ベイク画像を自動で大きくした材質", items)
        if coarse:
            from .options import MAX_BAKE_SIZE
            items = ["『%s』の材質『%s』(幅 %.0fm → 1px ≈ %.1fcm)" % (gn, mn, ext, ext * 100.0 / px) for gn, mn, px, ext in coarse]
            self.notes.warn(
                "次のオブジェクトはとても大きく、ベイク画像を上限の %dpx にしても 1px が %.1fcm より粗いため、MMD で近くから見ると模様がぼやけるかもしれません: %s%s。"
                "直し方: ①オブジェクトをいくつかに分ける(分けた物ごとに画像ができます) ②模様を画像テクスチャ(Image Texture)にして繰り返し(タイル)で貼る(画像はベイクせずそのままコピーします)"
                % (MAX_BAKE_SIZE, 2.0 * detail_cm, "、".join(items[:6]), " ほか%d件" % (len(items) - 6) if len(items) > 6 else ""))
            if len(items) > 6:
                self.notes.detail("上限の大きさでも模様が粗いオブジェクト", items)
        if skipped:
            mats = sorted({m for _g, m in skipped})
            if len(mats) > 8:
                self.notes.detail("ベイクの時間の上限を超えて単色にした材質", mats)
            self.notes.need_manual(
                "ベイク(模様を画像にする作業)の対象が多く、時間の上限(%s)を超えたため、残りの %d 個(オブジェクト×材質)は単色で書き出しています"
                "(対象の材質: %s%s)。\n"
                "  直し方: ①サイドバー(Nキー)の『Stage→PMX』タブ →『詳細設定』を開く →『ベイクの画像サイズ(px)』を 256 などに小さくし、『ベイクの細かさ(cm/px)』を 0 にして、もう一度変換する"
                "(大きい物は自動で画像が大きくなるので、細かさも 0 にしないと減りません。1枚あたりの時間が大きく減ります。コマンドラインでは --bake-size 256 --bake-detail 0)。"
                "②同じ見た目のオブジェクトを『リンク複製』(オブジェクトを選んで Alt+D)で作り直して、メッシュを共有する(同じ形は1回のベイクで済みます)。"
                "③模様を計算ではなく画像1枚(Image Texture)にしておく(画像ならベイク不要です)。"
                % (("%d分" % round(budget / 60.0)) if budget >= 90 else ("%d秒" % int(budget)), len(skipped), "、".join(mats[:8]), " ほか%d種類" % (len(mats) - 8) if len(mats) > 8 else "")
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
        if "発光色を色として使用" in inf.notes:
            self.notes.fixed(
                "材質『%s』は発光(Emission)を使っています。PMXには発光が無いので、発光色を材質の色として使いました" % v.name,
                "材質『%s』は発光(Emission)を使っています。PMXには発光が無いので、発光色を材質の色として使います" % v.name,
            )
        if inf.transmission_alpha:
            self.notes.fixed(
                "材質『%s』は Transmission(ガラスの透け)を使っています。PMXには無いので、半透明(不透明度 %d%%)で近似しました" % (v.name, round(inf.alpha_value * 100)),
                "材質『%s』は Transmission(ガラスの透け)を使っています。PMXには無いので、半透明(不透明度 %d%%)で近似します" % (v.name, round(inf.alpha_value * 100)),
            )
        if inf.glass_alpha:
            self.notes.fixed(
                "材質『%s』はガラス(Glass BSDF など)です。PMXには屈折が無いので、半透明(不透明度 %d%%)で近似しました" % (v.name, round(GLASS_ALPHA * 100)),
                "材質『%s』はガラス(Glass BSDF など)です。PMXには屈折が無いので、半透明(不透明度 %d%%)で近似します" % (v.name, round(GLASS_ALPHA * 100)),
            )
        if inf.holdout:
            self.notes.warn(
                "材質『%s』は Holdout(抜き)です。PMXには無いので、透明にして書き出しました。" % v.name,
                plan="材質『%s』は Holdout(抜き)です。PMXには無いので、変換すると透明にして書き出されます。" % v.name,
            )
        if inf.volume_only:
            self.notes.warn(
                "材質『%s』はボリューム(霧・光線の箱)だけでできています。PMXでは表せないので、不透明な塊にならないよう透明にして書き出しました。" % v.name,
                plan="材質『%s』はボリューム(霧・光線の箱)だけでできています。PMXでは表せないので、変換すると透明にして書き出されます。" % v.name,
            )
        return v

    def report_features(self):
        """PMX に無い性質(発光・金属)を使っている材質を、レポートの『確認してほしいこと』に1件でまとめて知らせる。"""
        def names(lst):
            return "、".join(lst[:8]) + (" ほか%d種類" % (len(lst) - 8) if len(lst) > 8 else "")
        em, me = list(self._emissive), list(self._metal)
        if len(em) > 8:
            self.notes.detail("光る材質(発光)", em)
        if len(me) > 8:
            self.notes.detail("金属・鏡面の材質", me)
        if em or me:
            lines = []
            if em:
                lines.append("光る材質(発光) %d種類: %s" % (len(em), names(em)))
            if me:
                lines.append("金属・鏡面の材質 %d種類: %s" % (len(me), names(me)))
            self.notes.warn(
                "PMX には発光も金属の質感も無いため、次の材質は色だけが入り、光り方・金属の光沢は再現されません(MMD では普通の色の面になります)。\n"
                + "\n".join("  " + x for x in lines) + "\n"
                "  光らせたいときは、MMD の AutoLuminous などのエフェクト(MME)を使うか、PMXエディタで材質の『環境色』を明るくしてください。"
            )
        nc = list(self._noncolor.items())
        if nc:
            self.notes.warn(
                "色に使っている画像の色空間が『Non-Color』になっている材質があります(%s)。Blender は Non-Color の画像を数値のまま明るく描きますが、"
                "MMD は画像を普通の色として使うので、MMD では元より暗く見えます。直し方: Blender の Image Texture ノードで、その画像の色空間(Color Space)を"
                "『sRGB』にして、もう一度変換してください(見た目も Blender 側で確認できます)。\n  材質と画像: %s"
                % ("、".join(n for n, _i in nc[:8]) + (" ほか%d種類" % (len(nc) - 8) if len(nc) > 8 else ""),
                   "、".join("『%s』(画像『%s』)" % (n, i) for n, i in nc[:8]) + (" ほか%d種類" % (len(nc) - 8) if len(nc) > 8 else ""))
            )
            if len(nc) > 8:
                self.notes.detail("色に使っている画像が Non-Color の材質", [n for n, _i in nc])
        if self._none_users:
            nu = list(self._none_users)
            self.notes.warn(
                "材質が1つも付いていない面を持つオブジェクトがあります(%d個: %s%s)。PMX では灰色の面になります(Blender でも既定の灰色で描かれます)。"
                "色を付けたいときは、Blender でそのオブジェクトに材質を付けてください。ジオメトリノードで作った形(特に Blender 4.2)は、"
                "元のオブジェクトの材質を引き継がないことがあります。その場合はノードに『Set Material』を足して材質を指定してください"
                % (len(nu), "、".join(nu[:8]), " ほか%d個" % (len(nu) - 8) if len(nu) > 8 else "")
            )
            if len(nu) > 8:
                self.notes.detail("材質が1つも付いていない面を持つオブジェクト", nu)
        grp = [n for n, g in self._metal.items() if g]
        if grp:
            self.notes.warn(
                "ノードグループの中に金属(Metallic)がある材質(%s)は、画像にベイクした色が元より暗くなることがあります。"
                "気になる場合は、材質のベースカラーを画像1枚か単色にしてください" % names(grp)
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
                v.memo = "材質なし"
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
                    "材質『%s』の Image Texture ノードに画像が設定されていません(使っているオブジェクト: %s)。いまは単色(灰色)で書き出しています。\n"
                    "  直し方: ①対象オブジェクトをクリックして選ぶ → ②画面上部のタブを『Shading』に切り替える → "
                    "③下に出るノード画面で『Image Texture』という箱を探し、画像欄の『開く』ボタンで画像を選ぶ → "
                    "④.blend を保存して、もう一度変換する。" % (v.name, self._users_text(mat))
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
                    searched = "、".join(self._searched_places())
                    if res.status == "missing":
                        self.notes.need_manual(
                            "材質『%s』の画像ファイル『%s』が見つかりません(使っているオブジェクト: %s)。いまは単色(灰色)で書き出しています。\n"
                            "  .blend に記録されている元の場所: %s\n"
                            "  自動で探したフォルダ: %s\n"
                            "  直し方:\n"
                            "  ① 画像ファイルを .blend と同じフォルダ(またはその下)に置いて、もう一度『PMXに変換』を押す(自動で見つかります)\n"
                            "  ② 置き場所が変わっただけなら、Blender のメニュー『ファイル』→『外部データ』→『見つからないファイルを探す』"
                            "(File > External Data > Find Missing Files)で画像のあるフォルダを選ぶ → .blend を保存 → もう一度変換\n"
                            "  ③ それでもだめなら、画面上のタブ『Shading』→ 上のオブジェクトをクリック → 下のノード画面の『Image Texture』の箱で"
                            "画像を選び直す → 保存 → 変換" % (v.name, split_name(res.source) or img.name, self._users_text(mat), res.source, searched)
                        )
                    elif res.io_error:
                        self.notes.need_manual(
                            "材質『%s』の画像『%s』を出力フォルダに書き出せませんでした(%s)。いまは単色(灰色)で書き出しています。\n"
                            "  直し方: 出力フォルダの状態(空き容量・権限・同期ソフト)を直してから、もう一度変換してください。"
                            % (v.name, img.name, res.message or res.status)
                        )
                    else:
                        self.notes.need_manual(
                            "材質『%s』の画像『%s』を書き出せませんでした(%s)。いまは単色(灰色)で書き出しています。\n"
                            "  直し方: 画像を PNG か JPEG で保存し直して Image Texture ノードに設定し、もう一度変換してください。"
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
                self._warn_once(("nouv", geom.key), "『%s』には UV マップがありません。画像の貼り付け位置が決まらず、単色に近い見た目になります。\n"
                    "直し方: そのオブジェクトを選ぶ → 3D ビューで Tab キー(編集モード)→ A キー(全選択)→ U キー → 『Smart UV Project』を選ぶ → "
                    "Tab キーで戻る → .blend を保存して、もう一度変換する。" % geom.name)
        elif uvn is not None and uvn not in geom.uv:
            self._warn_once(
                ("uvmiss", geom.key, uvn),
                "材質『%s』の画像は UV マップ『%s』を指定していますが、『%s』にはその UV マップがありません。先頭の UV を使いました。" % (v.name, uvn, geom.name),
                plan="材質『%s』の画像は UV マップ『%s』を指定していますが、『%s』にはその UV マップがありません。変換すると先頭の UV を使います。" % (v.name, uvn, geom.name),
            )
            uvn = geom.uv_default
        if v.uv_name not in (None, "DEFAULT") and uvn is not None and uvn == v.uv_name and uvn != geom.uv_default:
            self.notes.fixed(
                "材質『%s』は UV マップ『%s』を使う設定でした。PMXに書く UV にそのマップの値を使いました(UV の入れ替えは不要です)" % (v.name, uvn),
                "材質『%s』は UV マップ『%s』を使う設定です。PMXに書く UV にそのマップの値を使います" % (v.name, uvn),
            )
        if v.mapping is not None:
            m = v.mapping
            self.notes.fixed(
                "材質『%s』の Mapping ノード(位置%s・回転%s・拡大%s)を UV に反映しました(タイル模様も再現されます)" % (v.name, _fmt3(m["loc"]), _fmt3(m["rot"]), _fmt3(m["scale"])),
                "材質『%s』の Mapping ノード(位置%s・回転%s・拡大%s)を UV に反映します(タイル模様も再現されます)" % (v.name, _fmt3(m["loc"]), _fmt3(m["rot"]), _fmt3(m["scale"])),
            )
        return v, uvn

    def _users_text(self, mat):
        names = self._users.get(mat.as_pointer() if mat is not None else 0, [])
        if not names:
            return "不明"
        if len(names) > 3 and mat is not None:
            self.notes.detail("材質『%s』を使っているオブジェクト" % mat.name, names)
        return "、".join(names[:3]) + (" ほか%d個" % (len(names) - 3) if len(names) > 3 else "")

    def _searched_places(self):
        base = self.opts.source_blend or bpy.data.filepath
        if not base:
            return ["(保存されていない.blendのため探せません)"]
        import os
        d = os.path.dirname(os.path.abspath(base))
        return [d + " (下3階層まで)", os.path.dirname(d) + " (親フォルダと、その1階層下)"]

    # -- COMPLEX -----------------------------------------------------------------

    def _make_complex(self, geom, slot, mat, inf, mid):
        from . import bake   # bake.py は materials.py を読み込むので、ここで遅らせて読む
        br = self._bake_results.get((geom.key, slot))
        # ベイクした画像は形(UV)ごとに別物。単色に落とすとき(ベイクしない・失敗・時間切れ)は材質ごとに1つにまとめる
        baked_per_geom = (self.plan_mode and self.opts.bake) or (br is not None and br.ok)
        key = (mid, "C", geom.key) if baked_per_geom else (mid, "CF")
        v = self._variants.get(key)
        why = " / ".join(inf.reasons) if inf.reasons else "画像1枚では表せない構成"
        if v is not None:
            return v, (br.uv_name if (br and br.ok) else None)

        v = self._base_variant(key, mat, inf)
        uvn = None
        if self.plan_mode and self.opts.bake:
            v.baked = True
            # 「チェックだけ」でも、変換したときと同じテクスチャ数になるよう、予定の名前を確保しておく
            v.texture_rel, _ = self.exporter.reserve("%s_%s_baked" % (geom.name, mat.name), ".png")
            v.texture_source = "(ベイク予定)"
            v.diffuse = (1.0, 1.0, 1.0)
            if inf.alpha_mode == ALPHA_IMAGE:
                v.alpha_mode = ALPHA_IMAGE
            self.notes.fixed(
                "材質『%s』は画像1枚で表せない構成のため、ベイク(模様を画像にする処理)をしました(%s)" % (v.name, why),
                "材質『%s』は画像1枚で表せない構成のため、ベイク(模様を画像にする処理)で画像にします(%s)" % (v.name, why),
            )
        elif br is not None and br.ok:
            v.baked = True
            v.texture_rel = br.rel
            v.texture_source = "(ベイク)"
            v.diffuse = (1.0, 1.0, 1.0)
            v.uv_name = br.uv_name
            uvn = br.uv_name
            if br.has_alpha:
                v.alpha_mode = ALPHA_IMAGE
            self.notes.fixed(
                "材質『%s』は画像1枚で表せない構成(%s)のため、ベイク(模様を画像にする処理)で %d×%d の画像にしました(光や影は入れていません)" % (v.name, why, int(br.size or self.opts.bake_size), int(br.size or self.opts.bake_size)),
                "材質『%s』は画像1枚で表せない構成(%s)のため、ベイク(模様を画像にする処理)で画像にします" % (v.name, why),
            )
            if br.uv_created:
                self.notes.fixed(
                    "『%s』は貼り付け位置(UV)が無い・0〜1に収まっていない・重なっているのいずれかだったため、ベイク用の UV を自動で作りました(Smart UV Project)" % geom.name,
                    "『%s』は貼り付け位置(UV)が無い・0〜1に収まっていない・重なっているのいずれかなので、ベイク用の UV を自動で作ります(Smart UV Project)" % geom.name,
                )
        else:
            # ベイクしない・できなかった → 単色
            v.diffuse = self._flat_color(self._fallback_color(mat, inf))
            v.alpha_mode = ALPHA_VALUE if inf.alpha_mode == ALPHA_VALUE else ALPHA_OPAQUE
            if not self.opts.bake:
                self.notes.warn(
                    "材質『%s』は、画像1枚で表せない構成(%s)です。『模様をベイクする』がオフなので、単色(灰色)で書き出しました。"
                    "模様が必要なら、サイドバー(Nキー)の『Stage→PMX』タブ →『詳細設定』の『模様をベイクする』をオンにして、もう一度変換してください" % (v.name, why),
                    plan="材質『%s』は、画像1枚で表せない構成(%s)です。『模様をベイクする』がオフなので、変換すると単色(灰色)で書き出されます。"
                         "模様が必要なら、サイドバー(Nキー)の『Stage→PMX』タブ →『詳細設定』の『模様をベイクする』をオンにして、もう一度変換してください" % (v.name, why),
                )
            elif br is not None and br.message == bake.BUDGET_MESSAGE:
                pass   # 時間切れの分は prepare が1件にまとめて報告済み
            else:
                reason = br.message if br is not None else "ベイクが実行されませんでした"
                self.notes.need_manual(
                    "材質『%s』(画像1枚で表せない構成: %s)のベイクに失敗したため、単色(灰色)で書き出しています(%s)。\n"
                    "  直し方: ①対象オブジェクトを選び、右側のプロパティ一覧『マテリアル』タブ(赤い玉)の『サーフェス』で『ベースカラー』を画像1枚(または単色)にする → "
                    "②.blend を保存して、もう一度変換する。" % (v.name, why, reason)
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
