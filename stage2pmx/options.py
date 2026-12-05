# -*- coding: utf-8 -*-
"""
options.py
----------
変換オプションをまとめた入れ物。cli.py（コマンドライン）と __init__.py（画面）の両方が
同じ形で作り、build.run() に渡す。bpy には依存しない。
"""

from dataclasses import dataclass, field, asdict
from typing import Optional

VERSION = "0.2.1"
MAX_BAKE_SIZE = 4096


@dataclass
class Options:
    # 対象
    include_hidden: bool = False      # 隠したもの・レンダー無効・ビューレイヤー除外も含める

    # 材質・ベイク
    bake: bool = True                 # 画像1枚にならない材質を Cycles で画像にする
    bake_size: int = 1024
    bake_lighting: bool = False       # 実験的: Blender の光と影もベイクする
    bake_detail_cm: float = 1.0       # 大きい物ほどベイク画像を自動で大きくする目安(1px あたりの cm)。0 = 自動調整なし(全部 bake_size)
    flat_srgb: bool = True            # 単色の色を sRGB(画面で見える値)に直して書く。MMD は色管理をしないので、画像と同じ扱いにそろえる(オフ=Blender の数値のまま)

    # パーツ
    part_bones: bool = True           # パーツごとにボーンを作る
    part_morphs: bool = True          # パーツごとの「非表示」材質モーフを作る
    part_group: str = "auto"          # auto | object | collection
    part_limit: int = 100             # auto のとき、これを超えたらコレクション単位にまとめる

    # 分割
    split: str = "none"               # none | auto
    split_max_vertices: int = 300_000

    # 出力
    scale: float = 12.5
    preview: bool = True              # 変換前後のプレビュー画像（preview.py）
    model_name: Optional[str] = None

    # 内部用（cli.py が入れる）
    source_blend: Optional[str] = None   # 元の .blend のパス（画像探索・レポート表示用）

    def to_dict(self):
        return asdict(self)

    def normalized(self):
        """範囲外の値を安全側に丸めた複製を返す。"""
        o = Options(**self.to_dict())
        o.bake_size = int(max(16, min(MAX_BAKE_SIZE, o.bake_size)))   # MMD は 4096 を超える画像を読めない。メモリも爆発する(4096 で約 3.6GB)
        o.bake_detail_cm = float(max(0.0, min(100.0, o.bake_detail_cm or 0.0)))   # 0 = 自動調整なし
        o.scale = float(o.scale) if o.scale and o.scale > 0 else 12.5
        if o.part_group not in ("auto", "object", "collection"):
            o.part_group = "auto"
        if o.split not in ("none", "auto"):
            o.split = "none"
        o.split_max_vertices = int(max(1000, o.split_max_vertices))
        return o
