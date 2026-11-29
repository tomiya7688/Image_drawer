"""複数のマスク候補を多数決で合成し、マスクの自信度を出す(numpyだけで動く)。

マスクは1つの方式では壊れる(服や背景を髪と取る、ほぼ空になる等)。そこで候補を複数作り、
画素ごとの重み付き多数決で合わせ、最大の連結成分だけを残し、(面積・まとまり・枠の充填・肌の混入・
候補どうしの一致)から自信度を求める。自信度が低いマスクの判定は、確率を事前分布へ寄せて「分からない」にする。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

_COARSE = 128  # 連結成分を数える粗い格子の一辺


# {
#   責務: [ MaskQuality: マスクの品質指標と、それらをまとめた自信度(0〜1) ]
#   フィールド: [ area: 面積割合、compact: 最大連結成分の割合、fill: 外接枠の充填率、skin: 肌色の混入割合、agreement: 候補の一致(平均IoU)、score: 自信度 ]
# }
@dataclass(frozen=True)
class MaskQuality:
    area: float
    compact: float
    fill: float
    skin: float
    agreement: float
    score: float


def _iou(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


# {
#   責務: [ largest_components: 連結成分(4近傍)のうち、最大の成分の面積に対し一定割合以上のものだけ残す ]
#   処理: [ 1: 粗い格子へ縮める 2: 塗りつぶしで成分に分ける 3: 小さい成分を落とし、元の解像度へ戻す ]
#   引数: [ mask: 真偽の2次元配列、keep_ratio: 最大成分に対する残す下限の割合 ]
#   戻り値: [ kept: 残したマスク(元と同じ形) ]
# }
def largest_components(mask: NDArray[np.bool_], keep_ratio: float = 0.2) -> NDArray[np.bool_]:
    height, width = mask.shape
    if not mask.any():
        return mask.copy()
    step = max(1, max(height, width) // _COARSE)
    coarse = mask[::step, ::step]
    labels = np.zeros(coarse.shape, dtype=np.int32)
    sizes: list[int] = [0]
    for start in zip(*np.nonzero(coarse), strict=True):
        if labels[start]:
            continue
        label = len(sizes)
        labels[start] = label
        stack, count = [start], 0
        while stack:
            y, x = stack.pop()
            count += 1
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                inside = 0 <= ny < coarse.shape[0] and 0 <= nx < coarse.shape[1]
                if inside and coarse[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = label
                    stack.append((ny, nx))
        sizes.append(count)
    biggest = max(sizes)
    keep = np.array([size >= biggest * keep_ratio for size in sizes])
    keep[0] = False
    upsampled = np.kron(keep[labels], np.ones((step, step), dtype=bool))
    out = np.zeros_like(mask)
    h, w = min(height, upsampled.shape[0]), min(width, upsampled.shape[1])
    out[:h, :w] = upsampled[:h, :w]
    return out & mask


# {
#   責務: [ skin_fraction: マスク内で肌色(YCbCrの範囲)に当たる画素の割合を返す ]
#   引数: [ rgb: (H, W, 3)の0〜1、mask: (H, W)の真偽 ]
#   戻り値: [ fraction: 0〜1。マスクが空なら0 ]
# }
def skin_fraction(rgb: NDArray[np.float64], mask: NDArray[np.bool_]) -> float:
    if not mask.any():
        return 0.0
    r, g, b = (rgb[mask][:, i] * 255 for i in range(3))
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return float(((cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173) & (r > 95)).mean())


# {
#   責務: [ vote: 候補マスクを重み付き多数決で1枚にし、画素ごとの賛成割合も返す ]
#   引数: [ masks: 同じ形の真偽配列の並び、weights: 候補の重み(省略で均等)、threshold: 採用する賛成割合 ]
#   戻り値: [ (mask, support): 合成マスクと、画素ごとの賛成割合(0〜1) ]
#   エラー: [ ValueError: 候補が無い・形が違う・重みが不正 ]
# }
def vote(
    masks: list[NDArray[np.bool_]], weights: list[float] | None = None, threshold: float = 0.5
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    if not masks or any(m.shape != masks[0].shape for m in masks):
        raise ValueError("候補マスクが空、または形が揃っていません")
    w = np.ones(len(masks)) if weights is None else np.asarray(weights, dtype=np.float64)
    if len(w) != len(masks) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("重みが不正です")
    support = np.tensordot(w / w.sum(), np.stack(masks).astype(np.float64), axes=1)
    return support >= threshold, support


# {
#   責務: [ consensus: 候補を多数決で合わせ、最大成分だけ残し、品質指標と自信度を返す ]
#   処理: [ 1: vote 2: largest_components 3: 面積・まとまり・充填・肌・一致を求める 4: 各項を0〜1へ丸めて掛け合わせ自信度にする ]
#   引数: [ masks: 候補、rgb: (H, W, 3)の0〜1、weights: 候補の重み、area_range: 妥当な面積割合の範囲 ]
#   戻り値: [ (mask, quality): 合成マスクとMaskQuality ]
# }
def consensus(
    masks: list[NDArray[np.bool_]],
    rgb: NDArray[np.float64],
    weights: list[float] | None = None,
    area_range: tuple[float, float] = (0.01, 0.6),
) -> tuple[NDArray[np.bool_], MaskQuality]:
    voted, _ = vote(masks, weights)
    mask = largest_components(voted)
    area = float(mask.sum() / mask.size)
    compact = float(mask.sum() / voted.sum()) if voted.any() else 0.0
    if mask.any():
        ys, xs = np.nonzero(mask)
        fill = float(mask.sum() / ((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1)))
    else:
        fill = 0.0
    skin = skin_fraction(rgb, mask)
    pairs = [_iou(a, b) for i, a in enumerate(masks) for b in masks[i + 1 :]]
    agreement = float(np.mean(pairs)) if pairs else 1.0
    low, high = area_range
    area_term = (
        float(np.clip(min(area / low, (1 - area) / (1 - high)), 0, 1)) if mask.any() else 0.0
    )
    score = area_term * compact * min(1.0, fill / 0.15) * (1 - skin) * agreement
    return mask, MaskQuality(area, compact, fill, skin, agreement, float(np.clip(score, 0, 1)))


# {
#   責務: [ blend_with_prior: 自信度の低いマスクから出した確率を、事前分布へ寄せる ]
#   引数: [ prob: クラス確率、score: マスクの自信度(0〜1)、prior: 事前分布(省略で一様) ]
#   戻り値: [ blended: score*prob + (1-score)*prior ]
# }
def blend_with_prior(
    prob: NDArray[np.float64], score: float, prior: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    base = np.full_like(prob, 1.0 / prob.shape[-1]) if prior is None else prior
    return score * prob + (1 - score) * base
