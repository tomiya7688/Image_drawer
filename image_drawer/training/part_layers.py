"""髪の部位指定(HairSpec)から、部位ごとの描画層の計画と、層ごとに許す色の集合を作る。

描画エンジンは固定256色パレットで描く。部位の層を作り、層ごとに許す色番号を目標の色の範囲に絞れば、
色は方策の推測ではなく指定から決まる(行動の制限)。方策が決めるのは形・配置・どの層を塗るかだけになる。
ここは純粋な計画の生成で、エンジンの層作成・行動マスクへの接続は別に行う。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from image_drawer.training.hair_spec import HairSpec
from image_drawer.training.pencil_colors import palette_mask

# 下の層から順に重ねる(全体 -> 後ろ -> 横 -> 前 -> 部分の装飾)
Z_ORDER = (
    "hair",
    "back_hair",
    "side_hair",
    "tail",
    "bangs",
    "ahoge",
    "roots",
    "inner",
    "tips",
    "highlights",
)
COLOR_STAGE_ROLE = "base_color"  # 部位の層を作る工程の役割(固定の工程仕様に存在する)


# {
#   責務: [ LayerPlan: 1枚の部位層の計画。層ID・役割・部位・髪型・色・塗り方と、許す色番号の真偽(256) ]
# }
@dataclass(frozen=True)
class LayerPlan:
    layer_id: str
    role: str
    part: str
    style: str | None
    colors: tuple[str, ...]
    mode: str
    allowed: NDArray[np.bool_]


# {
#   責務: [ plan_hair_layers: HairSpecから、重なり順に並べた部位層の計画を作る ]
#   処理: [ 1: 色の指定がある部位だけを対象にする 2: 同じ部位・髪型の指定は後の指定で上書きする 3: グラデーションは線分、他は各色の和集合で許す色を決める 4: Z_ORDERで並べる ]
#   引数: [ spec: HairSpec ]
#   戻り値: [ plans: LayerPlanの並び(下の層が先) ]
# }
def plan_hair_layers(spec: HairSpec) -> list[LayerPlan]:
    latest: dict[tuple[str, str | None], LayerPlan] = {}
    for item in spec.parts:
        if not item.colors:
            continue
        suffix = f"{item.style}_{item.part}" if item.style else item.part
        latest[(item.part, item.style)] = LayerPlan(
            layer_id=f"hair_{suffix}",
            role=COLOR_STAGE_ROLE,
            part=item.part,
            style=item.style,
            colors=item.colors,
            mode=item.mode,
            allowed=palette_mask(list(item.colors), segment=item.mode == "gradient"),
        )
    return sorted(latest.values(), key=lambda plan: (Z_ORDER.index(plan.part), plan.layer_id))
