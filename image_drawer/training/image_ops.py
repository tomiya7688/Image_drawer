"""画像の縮小など、Policy側とReward側の両方が使う純関数(目標画像を知らない)。"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.typing import NDArray


MAX_BLOCK_FOR_RESHAPE = 4  # 実測: ブロックが大きい縮小は、小さい行列の積のほうが速い


# {
#   責務: [_box_weights: 長さsourceをtargetへ縮める面積重み行列(target, source)を作る]
#   処理: [各出力セルが覆う入力区間の重なり幅を重みにし、行ごとに和を1へ正規化する]
# }
@lru_cache(maxsize=256)
def _box_weights(source: int, target: int) -> NDArray[np.float64]:
    scale = source / target
    weights = np.zeros((target, source), dtype=np.float64)
    for row in range(target):
        low, high = row * scale, (row + 1) * scale
        for index in range(int(np.floor(low)), min(int(np.ceil(high)), source)):
            weights[row, index] = min(high, index + 1) - max(low, index)
    normalized = weights / weights.sum(axis=1, keepdims=True)
    normalized.flags.writeable = False  # キャッシュを共有するため読み取り専用にする
    return normalized


# {
#   責務: [
#     box_downscale: 画像を箱フィルタ(面積平均)でside x sideへ縮める
#   ]
#   引数: [image: (H, W, C)またはH==Wの(H, W), side: 出力一辺(H以下)]
#   戻り値: [scaled: (side, side, ...)のfloat64]
#   補足: [縮小率が小さい整数倍はブロック平均、それ以外は面積重み行列の積。値は面積平均で等しい(丸め誤差の範囲)]
#   エラー: [ValueError: 形状が不正、またはsideが入力より大きい]
# }
def box_downscale(image: NDArray[np.float64], side: int) -> NDArray[np.float64]:
    array = np.asarray(image, dtype=np.float64)
    if array.ndim not in (2, 3) or array.shape[0] != array.shape[1]:
        raise ValueError(f"正方形の画像を渡してください: shape={array.shape}")
    if not 1 <= side <= array.shape[0]:
        raise ValueError(f"sideは1〜{array.shape[0]}にしてください: {side}")
    block, remainder = divmod(array.shape[0], side)
    if (
        remainder == 0 and block <= MAX_BLOCK_FOR_RESHAPE
    ):  # 縮小率が小さい整数倍は、reshapeの平均のほうが速い
        shape = (side, block, side, block, *array.shape[2:])
        return array.reshape(shape).mean(axis=(1, 3))
    weights = _box_weights(array.shape[0], side)
    # 行方向、列方向の順に同じ重みを掛ける(分離可能な箱フィルタ)。
    rows = np.tensordot(weights, array, axes=([1], [0]))
    return np.moveaxis(np.tensordot(weights, rows, axes=([1], [1])), 0, 1)
