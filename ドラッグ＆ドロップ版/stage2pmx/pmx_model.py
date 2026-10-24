# PMX書き出し用の中間データ（Blenderに依存しない）
#
# 役割分担の契約:
#   build側（シーン→PmxModel）が、座標変換・UV反転・面の向き・材質の並び順まで
#   すべて「PMXファイルにそのまま書く値」に整えてから渡す。
#   writer側（PmxModel→.pmx）は値を変えずに、PMX 2.0 のバイナリに並べるだけ。
#
# 座標の約束（MMD Toolsの exporter と同じ規約。差分テストで必ず確認すること）:
#   位置   : Blenderワールド座標 (x, y, z) → PMX (x, z, y) * scale   （既定 scale=12.5）
#   法線   : Blender (x, y, z) → PMX (x, z, y)                        （正規化済み）
#   UV     : Blender (u, v) → PMX (u, 1 - v)
#   面     : 軸の入れ替えで左右が反転するため、Blenderの頂点順を反転して書く
#            （MMD Tools では exporter.py の反転判定と core/pmx の保存時反転の組み合わせで実現）
#   面の並び: material_face_counts の順に、材質ごとに連続して並べる

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

try:
    import numpy as np
except ImportError:  # Blender同梱のnumpyが前提。単体テスト用の保険
    np = None

Vec3 = Tuple[float, float, float]
Vec4 = Tuple[float, float, float, float]


@dataclass
class Material:
    name: str
    name_e: str = ""
    diffuse: Vec4 = (1.0, 1.0, 1.0, 1.0)
    specular: Vec3 = (0.0, 0.0, 0.0)
    shininess: float = 5.0
    ambient: Vec3 = (0.5, 0.5, 0.5)
    double_sided: bool = True
    ground_shadow: bool = True       # 地面影
    self_shadow_map: bool = True     # セルフシャドウマップに影を落とす
    self_shadow: bool = True         # セルフシャドウを受ける
    edge: bool = False               # 輪郭線
    edge_color: Vec4 = (0.0, 0.0, 0.0, 1.0)
    edge_size: float = 1.0
    texture: int = -1                # PmxModel.textures の番号。-1 = なし
    sphere: int = -1
    sphere_mode: int = 0             # 0=無効 1=乗算 2=加算 3=サブテクスチャ
    toon_shared: bool = True         # True: 共有トゥーン(toon01〜10) / False: textures の番号
    toon: int = 0                    # toon_shared=True なら 0〜9、False なら textures の番号（-1=なし）
    memo: str = ""
    face_count: int = 0              # この材質の三角形の数（PMXには *3 した頂点インデックス数を書く）


@dataclass
class Bone:
    name: str
    name_e: str = ""
    position: Vec3 = (0.0, 0.0, 0.0)  # PMX座標
    parent: int = -1
    layer: int = 0
    tail_offset: Vec3 = (0.0, 1.0, 0.0)  # 表示用の向き（tail_bone を使わない場合）
    rotatable: bool = True
    movable: bool = True
    visible: bool = True
    operable: bool = True


@dataclass
class MaterialMorphOffset:
    material: int                    # -1 = 全材質
    operation: int = 0               # 0=乗算 1=加算
    diffuse: Vec4 = (1.0, 1.0, 1.0, 1.0)
    specular: Vec3 = (1.0, 1.0, 1.0)
    shininess: float = 1.0
    ambient: Vec3 = (1.0, 1.0, 1.0)
    edge_color: Vec4 = (1.0, 1.0, 1.0, 1.0)
    edge_size: float = 1.0
    texture_factor: Vec4 = (1.0, 1.0, 1.0, 1.0)
    sphere_factor: Vec4 = (1.0, 1.0, 1.0, 1.0)
    toon_factor: Vec4 = (1.0, 1.0, 1.0, 1.0)


@dataclass
class Morph:
    name: str
    name_e: str = ""
    panel: int = 4                   # 1=眉 2=目 3=口 4=その他
    offsets: List[MaterialMorphOffset] = field(default_factory=list)  # 材質モーフのみ扱う


@dataclass
class DisplayFrame:
    name: str
    name_e: str = ""
    special: bool = False            # "Root" と "表情" は special=True
    items: List[Tuple[int, int]] = field(default_factory=list)  # (0=ボーン / 1=モーフ, 番号)


@dataclass
class PmxModel:
    name: str
    name_e: str = ""
    comment: str = ""
    comment_e: str = ""

    # 頂点（N = 頂点数）。numpy 配列を推奨（大きなステージでも速く書けるように）
    positions: "np.ndarray" = None   # (N, 3) float32
    normals: "np.ndarray" = None     # (N, 3) float32
    uvs: "np.ndarray" = None         # (N, 2) float32
    bone_indices: "np.ndarray" = None  # (N,) int32。全頂点 BDEF1（ウェイト1.0）
    edge_scale: float = 1.0          # 全頂点共通のエッジ倍率

    # 面（M = 三角形数）。値は頂点番号。material の face_count の順に連続して並ぶ
    faces: "np.ndarray" = None       # (M, 3) int64/int32

    textures: List[str] = field(default_factory=list)  # PMXから見た相対パス。区切りは "\\"
    materials: List[Material] = field(default_factory=list)
    bones: List[Bone] = field(default_factory=list)    # bones[0] は "全ての親"
    morphs: List[Morph] = field(default_factory=list)
    display_frames: List[DisplayFrame] = field(default_factory=list)  # [0]=Root, [1]=表情 は必須

    def vertex_count(self) -> int:
        return 0 if self.positions is None else len(self.positions)

    def face_count(self) -> int:
        return 0 if self.faces is None else len(self.faces)
