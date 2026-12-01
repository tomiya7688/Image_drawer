"""日英の同義語・タグ形式を正規化し、属性(色・位置・大きさ・主題・明暗)の有無を並べる辞書encoder。"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
from numpy.typing import NDArray

# 属性の種別 -> 値 -> 同義語(日本語・英語・タグ形式)。判定は小文字・NFKC・"_"を空白にした文への
# 部分文字列一致。誤爆しやすい1文字の語(例: 金・銀)は、色の文脈で現れる形に限る
LEXICON: dict[str, dict[str, tuple[str, ...]]] = {
    "color": {
        "red": ("赤", "あか", "red", "crimson", "scarlet"),
        "blue": ("青", "あお", "blue", "navy", "azure"),
        "green": ("緑", "みどり", "green"),
        "yellow": ("黄", "yellow"),
        "black": ("黒", "くろ", "black"),
        "white": ("白", "しろ", "white"),
        "pink": ("桃", "ピンク", "pink"),
        "gray": ("灰", "グレー", "gray", "grey"),
        "orange": ("橙", "オレンジ", "orange"),
        "purple": ("紫", "パープル", "purple", "violet"),
        "brown": ("茶", "ブラウン", "brown"),
        "gold": ("金色", "金髪", "ゴールド", "gold", "blonde"),
        "silver": ("銀色", "銀髪", "シルバー", "silver"),
        "cyan": ("水色", "シアン", "cyan", "aqua", "light blue"),
    },
    "brightness": {
        "bright": ("明る", "bright", "light", "pastel"),
        "dark": ("暗", "dark", "dim", "night"),
    },
    "position": {
        "top": ("上", "top", "upper"),
        "bottom": ("下", "bottom", "lower"),
        "left": ("左", "left"),
        "right": ("右", "right"),
        "center": ("中央", "真ん中", "center", "middle"),
    },
    "size": {
        "large": ("大き", "巨大", "large", "big", "huge"),
        "small": ("小さ", "小型", "small", "tiny", "little"),
    },
    "shape": {
        "square": ("正方形", "四角", "square", "rectangle", "長方形"),
        "circle": ("円", "丸", "circle", "round"),
        "triangle": ("三角", "triangle"),
        "line": ("線", "line", "stripe", "縞"),
    },
    "subject": {
        "person": (
            "人物",
            "少女",
            "少年",
            "女の子",
            "男の子",
            "女性",
            "男性",
            "girl",
            "boy",
            "woman",
            "man",
            "1girl",
            "1boy",
            "person",
            "character",
        ),
        "landscape": ("風景", "景色", "landscape", "scenery"),
        "sky": ("空", "雲", "sky", "cloud"),
        "mountain": ("山", "mountain"),
        "sea": ("海", "波", "sea", "ocean", "beach"),
        "forest": ("森", "木", "forest", "tree"),
        "city": ("街", "都市", "建物", "city", "building", "street"),
        "animal": ("猫", "犬", "動物", "鳥", "cat", "dog", "animal", "bird"),
        "flower": ("花", "flower"),
        "water": ("水面", "川", "water", "river", "lake"),
    },
    "person_attr": {
        "long_hair": ("長髪", "ロングヘア", "long hair"),
        "short_hair": ("短髪", "ショートヘア", "short hair"),
        "eyes": ("瞳", "目", "eyes"),
        "dress": ("ドレス", "制服", "着物", "dress", "uniform", "kimono"),
        "smile": ("笑", "smile"),
    },
    "style": {
        "anime": ("アニメ", "イラスト", "anime", "illustration", "manga"),
        "watercolor": ("水彩", "watercolor"),
        "sketch": ("スケッチ", "線画", "sketch", "lineart", "line art"),
        "simple": ("シンプル", "単純", "simple", "minimal"),
    },
}
SLOTS: tuple[tuple[str, str], ...] = tuple(
    (category, value) for category, values in LEXICON.items() for value in values
)


# {
#   責務: [ _compile: 同義語の並びから判定用の正規表現を作る。英数字の語は単語境界で一致させ、
#   "red"が"scared"に当たるような誤爆を防ぐ。日本語は部分一致 ]
# }
def _compile(words: tuple[str, ...]) -> re.Pattern[str]:
    parts = [
        rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])" if w.isascii() else re.escape(w) for w in words
    ]
    return re.compile("|".join(parts))


PATTERNS: dict[tuple[str, str], re.Pattern[str]] = {
    (category, value): _compile(words)
    for category, values in LEXICON.items()
    for value, words in values.items()
}
WEIGHT_PATTERN = re.compile(
    r"[()\[\]{},、。]|:\s*\d+(?:\.\d+)?"
)  # 括弧・読点・(red hair:1.2)の重み


# {
#   責務: [ normalize_prompt: NFKC・小文字化し、タグ形式の"_"と重み記法を除いた文を返す ]
#   処理: [ 1: NFKCと小文字化 2: 重み記法・括弧を除く 3: "_"を空白に 4: 空白を畳む ]
#   引数: [ text: 文章またはタグ列 ]
#   戻り値: [ normalized: 正規化した文字列 ]
# }
def normalize_prompt(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = WEIGHT_PATTERN.sub(" ", text).replace("_", " ")
    return " ".join(text.split())


# {
#   責務: [
#     AttributeLexiconEncoder: 辞書の各属性が文に現れるかを0/1で並べ、L2正規化する。
#     同義語・日英・タグ形式を同じ属性へ寄せ、事前学習埋め込みが苦手な色などの差を明示する。
#     学習パラメータを持たない
#   ]
#   フィールド: [ dim: 属性の数 + 1(該当なしの印), encoder_version: 版 ]
# }
class AttributeLexiconEncoder:
    encoder_version = "attribute-lexicon-v1"
    dim = len(SLOTS) + 1

    # {
    #   責務: [ attributes: 文に現れる属性の(種別, 値)の集合を返す ]
    #   処理: [ 1: 正規化 2: 各属性の同義語の部分一致を調べる ]
    #   引数: [ training_prompt: 学習用の文章 ]
    #   戻り値: [ found: {(category, value)} ]
    # }
    def attributes(self, training_prompt: str) -> set[tuple[str, str]]:
        text = normalize_prompt(training_prompt)
        return {slot for slot in SLOTS if PATTERNS[slot].search(text)}

    # {
    #   責務: [ encode: 属性の有無のベクトルをL2ノルム1で返す。属性が無ければ該当なしの印だけ立てる ]
    #   引数: [ training_prompt: 学習用の文章 ]
    #   戻り値: [ vector: 形状(dim,)のfloat32 ]
    #   エラー: [ ValueError: 空文字・空白のみ ]
    # }
    def encode(self, training_prompt: str) -> NDArray[np.float32]:
        if not training_prompt.strip():
            raise ValueError("training_promptが空です")
        found = self.attributes(training_prompt)
        vector = np.zeros(self.dim, dtype=np.float64)
        for index, slot in enumerate(SLOTS):
            if slot in found:
                vector[index] = 1.0
        if not found:
            vector[-1] = 1.0
        return (vector / float(np.linalg.norm(vector))).astype(np.float32)
