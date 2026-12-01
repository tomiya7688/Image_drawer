"""promptの「要素 → 色」の対応(髪=青、目=赤など)を取り出し、要素ごとの領域で色の一致を採点する。

辞書encoder(text_encoder_lexicon)は「青」「赤」の有無を袋として持つだけで、
「青い髪・赤い目」と「赤い髪・青い目」を区別できない。ここでは色を要素へ結び付ける。
領域(マスク)は、描画の層、またはセグメンテーション(SAM 3等)が与える。
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
from numpy.typing import NDArray

from image_drawer.training.prompt_reward import _ALIAS, _NAMES, PRESENT_AT, _COLORS
from image_drawer.training.text_encoder_lexicon import LEXICON, PATTERNS

# 要素名 -> 同義語(日英・タグ形式)。英数字の語は単語境界、日本語は部分一致
ELEMENTS: dict[str, tuple[str, ...]] = {
    "hair": ("髪", "ヘア", "hair"),
    "eyes": ("瞳", "目", "eyes", "eye"),
    "clothes": (
        "服",
        "制服",
        "ドレス",
        "着物",
        "シャツ",
        "スカート",
        "ジャケット",
        "コート",
        "dress",
        "uniform",
        "kimono",
        "shirt",
        "skirt",
        "jacket",
        "coat",
        "clothes",
        "hoodie",
        "sweater",
    ),  # fmt: skip
    "skin": ("肌", "skin"),
    "background": ("背景", "background"),
}
ELEMENT_NAMES = tuple(ELEMENTS)
_ELEMENT_PATTERNS = {
    name: re.compile(
        "|".join(
            rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])" if w.isascii() else re.escape(w)
            for w in words
        )
    )
    for name, words in ELEMENTS.items()
}
_SEGMENT_SPLIT = re.compile(r"[,、。;\n]")
_WEIGHT = re.compile(r"[()\[\]]|:\s*\d+(?:\.\d+)?")
_LEFT_WHITE_COLORS = {"white"}


# {
#   責務: [ _color_spans: 1つの区間にある色の語の位置を、長い語を優先して重ならないように返す ]
#   引数: [ segment: 正規化した区間の文字列 ]
#   戻り値: [ spans: (開始, 終了, 正規名)の並び。goldはyellow、silverはgrayへ寄せる ]
# }
def _color_spans(segment: str) -> list[tuple[int, int, str]]:
    found = [
        (m.start(), m.end(), value)
        for value, pattern in ((value, PATTERNS[("color", value)]) for value in LEXICON["color"])
        for m in pattern.finditer(segment)
    ]
    found.sort(key=lambda s: (-(s[1] - s[0]), s[0]))  # 長い語(light blue)を先に取る
    taken: list[tuple[int, int, str]] = []
    for start, end, value in found:
        if all(end <= s or start >= e for s, e, _ in taken):
            taken.append((start, end, _ALIAS.get(value, value)))
    return sorted(taken)


# {
#   責務: [ element_colors: promptから「要素 -> 色」の対応を取り出す ]
#   処理: [
#     1: NFKC・小文字化し、読点・句点・改行で区間に分ける(区間をまたいで結び付けない)
#     2: 区間ごとに、色の語と要素の語の位置を調べる
#     3: 距離の近い順に、1つの要素へ1つの色、1つの色の語は1つの要素にだけ結び付ける(同距離なら色が前を優先)
#   ]
#   引数: [ prompt: 学習用prompt ]
#   戻り値: [ bound: 要素名から色名(prompt_reward._NAMESの語)への対応。結び付かない要素は含まない ]
# }
def element_colors(prompt: str) -> dict[str, str]:
    text = unicodedata.normalize("NFKC", prompt).lower()
    text = _WEIGHT.sub(" ", text).replace("_", " ")
    bound: dict[str, str] = {}
    for segment in _SEGMENT_SPLIT.split(text):
        colors = _color_spans(segment)
        pairs: list[tuple[int, int, str, int]] = []
        for name, pattern in _ELEMENT_PATTERNS.items():
            for match in pattern.finditer(segment):
                for index, (start, end, _) in enumerate(colors):
                    if end <= match.start():  # 色が要素の前: 「blue hair」「青い髪」
                        pairs.append((match.start() - end, 0, name, index))
                    elif start >= match.end():  # 色が要素の後: 「髪は青」
                        pairs.append((start - match.end(), 1, name, index))
                    else:  # 語が重なる: 「金髪」「銀髪」
                        pairs.append((0, 0, name, index))
        used_colors: set[int] = set()
        for _, _, name, index in sorted(pairs):
            if name in bound or index in used_colors:
                continue
            bound[name] = colors[index][2]
            used_colors.add(index)
    return {name: color for name, color in bound.items() if color in _NAMES}


# {
#   責務: [ element_slot_vector: 要素×色の対応を、(要素, 色)の0/1ベクトルにする。「青い髪+赤い目」と「赤い髪+青い目」が別のベクトルになる ]
#   引数: [ prompt: 学習用prompt ]
#   戻り値: [ vector: 形状(要素数*色数,)のfloat32(L2正規化はしない) ]
# }
def element_slot_vector(prompt: str) -> NDArray[np.float32]:
    vector = np.zeros(len(ELEMENT_NAMES) * len(_NAMES), dtype=np.float32)
    for name, color in element_colors(prompt).items():
        vector[ELEMENT_NAMES.index(name) * len(_NAMES) + _NAMES.index(color)] = 1.0
    return vector


# {
#   責務: [
#     element_color_adherence: 要素ごとの領域の中で、指定された色が描かれているかを平均する
#   ]
#   処理: [
#     1: promptから要素と色の対応を取り出す(白の指定と、領域が無い要素は採点しない)
#     2: 要素の領域の画素を最も近い代表色へ分類し、指定色の割合/PRESENT_ATを1で頭打ちにする
#     3: 領域が小さくても面積に引きずられないよう、領域内の割合で測る
#   ]
#   引数: [ rgb: 画像(高さ, 幅, 3、0〜1)、prompt: 学習用prompt、masks: 要素名から真偽マスク(高さ, 幅)への対応 ]
#   戻り値: [ score: 0〜1。採点できる要素が無ければ0 ]
# }
def element_color_adherence(
    rgb: NDArray[np.float64], prompt: str, masks: dict[str, NDArray[np.bool_]]
) -> float:
    scores = []
    for name, color in element_colors(prompt).items():
        mask = masks.get(name)
        if mask is None or color in _LEFT_WHITE_COLORS or not mask.any():
            continue
        pixels = rgb[mask]
        distance = ((pixels[:, None, :] - _COLORS[None, :, :]) ** 2).sum(axis=2)
        share = float((distance.argmin(axis=1) == _NAMES.index(color)).mean())
        scores.append(min(1.0, share / (PRESENT_AT * 4)))  # 領域内では全体より高い割合を要求する
    return float(np.mean(scores)) if scores else 0.0
