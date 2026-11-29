"""色鉛筆の粒度の色定義と、領域の色が指示に合うかのなめらかな採点。

固定256色パレット(6x6x6の立方体+グレー)は色の名前を持たない。筆圧や濃淡で同じ色でも明るさは変わる。
そこで色を24個の代表色(色鉛筆のセット程度)で定義し、近い色は同じ色として扱う。
採点は Lab での距離にする。明るさの差は軽く、色相と鮮やかさの差を重く見る。
プロンプトに色名が複数あれば、2色の間の線分上のどこでも高く採点する(blue と light blue なら中間)。
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
from numpy.typing import NDArray

from image_drawer.training.region_color import srgb_to_lab

# 代表色(色鉛筆24色相当)。名前 -> sRGB8
ANCHORS: dict[str, tuple[int, int, int]] = {
    "red": (200, 30, 40),
    "scarlet": (230, 70, 40),
    "orange": (240, 140, 30),
    "gold": (225, 175, 40),
    "yellow": (245, 220, 60),
    "cream": (250, 240, 190),
    "lime": (160, 200, 60),
    "green": (50, 160, 70),
    "dark_green": (20, 90, 50),
    "teal": (30, 150, 150),
    "light_blue": (140, 200, 235),
    "sky_blue": (70, 150, 220),
    "blue": (40, 80, 200),
    "navy": (25, 40, 110),
    "purple": (120, 60, 170),
    "lavender": (190, 170, 225),
    "magenta": (200, 50, 140),
    "pink": (245, 150, 180),
    "light_pink": (250, 210, 220),
    "brown": (120, 70, 40),
    "tan": (200, 160, 110),
    "black": (25, 25, 30),
    "gray": (140, 140, 145),
    "white": (245, 245, 245),
}

# 色の語 -> 代表色(英語・日本語)。長い語を先に照合する
WORDS: dict[str, str] = {
    "light blue": "light_blue", "lightblue": "light_blue", "水色": "light_blue", "空色": "light_blue",
    "sky blue": "sky_blue", "skyblue": "sky_blue", "dark blue": "navy", "navy": "navy", "紺": "navy",
    "light pink": "light_pink", "pale pink": "light_pink", "dark green": "dark_green",
    "dark red": "red", "light brown": "tan", "dark brown": "brown",
    "blonde": "gold", "blond": "gold", "金髪": "gold", "金": "gold", "gold": "gold",
    "silver": "gray", "silver hair": "gray", "銀": "gray", "grey": "gray", "gray": "gray", "灰": "gray",
    "red": "red", "赤": "red", "orange": "orange", "橙": "orange", "オレンジ": "orange",
    "yellow": "yellow", "黄": "yellow", "green": "green", "緑": "green", "teal": "teal", "aqua": "teal",
    "cyan": "light_blue", "blue": "blue", "青": "blue", "purple": "purple", "violet": "purple",
    "紫": "purple", "lavender": "lavender", "magenta": "magenta", "pink": "pink", "桃": "pink",
    "ピンク": "pink", "brown": "brown", "茶": "brown", "black": "black", "黒": "black",
    "white": "white", "白": "white", "cream": "cream", "tan": "tan", "beige": "tan",
}  # fmt: skip
_PATTERN = re.compile(
    "|".join(
        (r"(?<![a-z])" + re.escape(w) + r"(?![a-z])") if w.isascii() else re.escape(w)
        for w in sorted(WORDS, key=len, reverse=True)
    )
)
LIGHTNESS_WEIGHT = 0.25  # 明るさの差の重み(筆圧・濃淡を許す)
TOLERANCE = 22.0  # この距離以内なら「その色の範囲」
PRESENT_AT = 0.5  # 範囲内の画素がこの割合以上なら満点
_LAB = {name: srgb_to_lab(np.array([[c / 255 for c in rgb]]))[0] for name, rgb in ANCHORS.items()}


# {
#   責務: [ color_words: テキストから色の語を出現順に取り出し、代表色の名前へ直す(重複は除く) ]
#   引数: [ text: プロンプトなどの文字列 ]
#   戻り値: [ names: 代表色の名前の並び ]
# }
def color_words(text: str) -> list[str]:
    lowered = unicodedata.normalize("NFKC", text).lower()
    names: list[str] = []
    for match in _PATTERN.finditer(lowered):
        name = WORDS[match.group(0)]
        if name not in names:
            names.append(name)
    return names


# {
#   責務: [ color_spans: テキストから色の語の位置と代表色を出現順に返す(重複を除かない。部位ごとの割り当て用) ]
#   引数: [ text: 文字列(NFKC・小文字化済みを渡す) ]
#   戻り値: [ spans: (開始, 終了, 代表色の名前)の並び ]
# }
def color_spans(text: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), WORDS[m.group(0)]) for m in _PATTERN.finditer(text)]


# {
#   責務: [ distance_to_segment: Lab画素から、代表色の線分(1色なら点)までの重み付き距離を返す ]
#   処理: [ 1: 明るさの軸を LIGHTNESS_WEIGHT の平方根で縮める 2: 点と線分の最短距離 ]
#   引数: [ lab: (N, 3)、targets: 代表色の名前(1色以上) ]
#   戻り値: [ distance: 長さNの距離 ]
# }
def distance_to_segment(lab: NDArray[np.float64], targets: list[str]) -> NDArray[np.float64]:
    scale = np.array([LIGHTNESS_WEIGHT**0.5, 1.0, 1.0])
    points = lab * scale
    ends = [_LAB[name] * scale for name in targets]
    best = np.full(len(points), np.inf)
    for a, b in zip(ends, ends[1:] or [ends[0]], strict=False):
        direction = b - a
        length = float(direction @ direction)
        t = (
            np.zeros(len(points))
            if length == 0
            else np.clip((points - a) @ direction / length, 0, 1)
        )
        closest = a + t[:, None] * direction
        best = np.minimum(best, np.linalg.norm(points - closest, axis=1))
    return best


# {
#   責務: [ palette_mask: 固定256色パレットのうち、目標(代表色または線分)の範囲に入る色番号の真偽を返す ]
#   処理: [ 1: パレット全色をLabにする 2: 目標までの距離がTOLERANCE未満の色を真にする 3: 1色も無ければ最も近い3色を真にする ]
#   引数: [ targets: 代表色の名前(1色以上)、segment: Trueなら線分上(グラデーション)、Falseなら各色の範囲の和集合 ]
#   戻り値: [ mask: 長さ256の真偽 ]
# }
def palette_mask(targets: list[str], segment: bool = False) -> NDArray[np.bool_]:
    from image_drawer.drawing.palette import PALETTE

    lab = srgb_to_lab(np.array(PALETTE, dtype=np.float64) / 255.0)
    groups = [targets] if segment else [[name] for name in targets]
    mask = np.zeros(len(lab), dtype=bool)
    for group in groups:
        distance = distance_to_segment(lab, group)
        found = distance < TOLERANCE
        if not found.any():
            found[np.argsort(distance)[:3]] = True
        mask |= found
    return mask


# {
#   責務: [ nearest_anchor: 領域の画素の中央の色に最も近い代表色の名前を返す(読み出し用) ]
#   引数: [ pixels: (N, 3)の0〜1のRGB ]
#   戻り値: [ name: 代表色の名前 ]
# }
def nearest_anchor(pixels: NDArray[np.float64]) -> str:
    median = np.median(srgb_to_lab(pixels), axis=0, keepdims=True)
    return min(ANCHORS, key=lambda n: float(distance_to_segment(median, [n])[0]))


# {
#   責務: [ pencil_adherence: 領域の色が、テキストの色(複数なら間の線分)の範囲に入る度合いを0〜1で返す ]
#   処理: [ 1: テキストから代表色を取り出す 2: 画素ごとの線分までの距離 3: TOLERANCE以内の画素の割合を PRESENT_AT で満点にする ]
#   引数: [ pixels: (N, 3)の0〜1のRGB(領域の画素)、text: 色を含む文字列 ]
#   戻り値: [ score: 0〜1。色の語が無い・画素が無ければ None ]
# }
def pencil_adherence(pixels: NDArray[np.float64], text: str) -> float | None:
    targets = color_words(text)
    if not targets or len(pixels) == 0:
        return None
    distance = distance_to_segment(srgb_to_lab(pixels), targets)
    return float(min(1.0, (distance < TOLERANCE).mean() / PRESENT_AT))
