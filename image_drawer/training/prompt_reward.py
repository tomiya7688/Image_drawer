"""promptの属性(色)と、描いた画像の一致を採点する。目標画像を使わない。

目標画像との類似度は、promptの色の違いが小さな差にしかならず、方策がpromptを使わなくても
ほぼ同じ値になる(design_trainer.md 12.9〜12.10)。promptが名指しした色が描かれているか、
名指しされていない色が描かれていないかを直接採点して、prompt固有の信号を作る。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from image_drawer.training.text_encoder_lexicon import AttributeLexiconEncoder

# 色名 -> 代表RGB(0〜1)。辞書(text_encoder_lexicon)の色のうち、画素の分類に使うもの
_PALETTE: dict[str, tuple[float, float, float]] = {
    "red": (220 / 255, 40 / 255, 40 / 255),
    "blue": (50 / 255, 80 / 255, 220 / 255),
    "green": (50 / 255, 170 / 255, 70 / 255),
    "yellow": (240 / 255, 220 / 255, 40 / 255),
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
    "pink": (240 / 255, 130 / 255, 190 / 255),
    "gray": (128 / 255, 128 / 255, 128 / 255),
    "orange": (240 / 255, 140 / 255, 30 / 255),
    "purple": (140 / 255, 60 / 255, 190 / 255),
    "brown": (120 / 255, 75 / 255, 40 / 255),
    "cyan": (40 / 255, 170 / 255, 170 / 255),
}
_ALIAS = {"gold": "yellow", "silver": "gray"}  # 辞書にあるが分類には別の色として使わない
PRESENT_AT = 0.08  # 名指しされた色が、画面のこの割合以上あれば「描かれている」とする
_NAMES = tuple(_PALETTE)
_COLORS = np.array([_PALETTE[name] for name in _NAMES])
_LEXICON = AttributeLexiconEncoder()


# {
#   責務: [ prompt_colors: promptが名指しした色の名前(英語の正規名)の集合を返す。goldはyellow、silverはgrayに寄せる ]
#   引数: [ prompt: 学習用prompt ]
#   戻り値: [ colors: 色名の集合 ]
# }
def prompt_colors(prompt: str) -> set[str]:
    found = {value for category, value in _LEXICON.attributes(prompt) if category == "color"}
    return {_ALIAS.get(name, name) for name in found}


# {
#   責務: [
#     color_shares_of: 画像の画素を最も近い代表色へ分類し、色ごとの面積割合を返す
#   ]
#   引数: [ rgb: 形状(高さ, 幅, 3)の0〜1のfloat ]
#   戻り値: [ shares: 色名から割合への対応(合計1) ]
# }
def color_shares_of(rgb: NDArray[np.float64]) -> dict[str, float]:
    flat = rgb.reshape(-1, 3)
    distance = ((flat[:, None, :] - _COLORS[None, :, :]) ** 2).sum(axis=2)
    counts = np.bincount(distance.argmin(axis=1), minlength=len(_NAMES))
    return {name: float(counts[i]) / len(flat) for i, name in enumerate(_NAMES)}


# {
#   責務: [
#     color_adherence: promptが名指しした色の有無と、名指しされていない色の混入を1つの値にする
#   ]
#   処理: [
#     1: 名指しされた白以外の色ごとに min(1, 割合 / PRESENT_AT) を平均する(描かれているか)
#     2: 名指しされていない、白以外の色の割合の合計を引く(余計な色が無いか)
#     3: 白以外の色の指定が無ければ0(採点しない)
#   ]
#   引数: [ rgb: 描いた画像(0〜1)、prompt: 学習用prompt ]
#   戻り値: [ score: -1〜1。大きいほどpromptの色に合う ]
# }
def color_adherence(rgb: NDArray[np.float64], prompt: str) -> float:
    wanted = prompt_colors(prompt) - {"white"}
    if not wanted:
        return 0.0
    shares = color_shares_of(rgb)
    presence = sum(min(1.0, shares[name] / PRESENT_AT) for name in wanted) / len(wanted)
    allowed = wanted | {"white"}
    stray = sum(share for name, share in shares.items() if name not in allowed)
    return presence - stray
