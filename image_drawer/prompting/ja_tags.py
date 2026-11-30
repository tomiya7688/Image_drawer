"""日本語の指示を、Danbooru系のタグ(WD・PixAIの語彙)へ決定的に翻訳する。

層の構成(上から順に試し、結果を合わせる):
1. 構成規則: 「青い髪」「赤い目」のように、色 + 属性を blue_hair / red_eyes へ組み立てる。
2. 辞書: 日本語 -> タグの対応表(JSON)を、長い語から照合する。表は別に用意して読み込む。
語彙(selected_tags.csvのタグ名)が与えられたときは、語彙にあるタグだけを返す。
辞書にない語を埋め込みで最近傍検索する層は、別モジュールで足す(ここでは扱わない)。
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# 日本語の色 -> Danbooruの色語(髪・目の色の接頭辞)。候補は語彙にあるものを先頭から採る
COLORS: dict[str, tuple[str, ...]] = {
    "青": ("blue",), "赤": ("red",), "桃": ("pink",), "ピンク": ("pink",), "緑": ("green",),
    "紫": ("purple",), "茶": ("brown",), "黒": ("black",), "白": ("white",), "灰": ("grey",),
    "グレー": ("grey",), "橙": ("orange",), "オレンジ": ("orange",), "水色": ("aqua", "light_blue"),
    "金": ("blonde", "yellow"), "黄": ("yellow", "blonde"), "銀": ("silver", "grey"),
    "紺": ("blue",), "空色": ("light_blue", "aqua"),
}  # fmt: skip
# 属性 -> (日本語の語, タグの接尾辞)
ATTRIBUTES: dict[str, tuple[str, ...]] = {
    "hair": ("髪の毛", "髪", "ヘア"),
    "eyes": ("瞳", "目", "眼"),
}
# 髪の塗り方などの固定の対応(語彙にあれば採る)
FIXED: dict[str, tuple[str, ...]] = {
    "ツートン": ("two-tone_hair",),
    "グラデーション": ("gradient_hair",),
    "グラデ": ("gradient_hair",),
    "インナーカラー": ("colored_inner_hair",),
    "メッシュ": ("streaked_hair",),
    "組み合わせ": ("multicolored_hair",),
}
# 動物 -> 英語。「猫耳」「猫の耳」「狐のしっぽ」を cat_ears / fox_tail へ組み立てる
ANIMALS: dict[str, str] = {
    "猫": "cat", "犬": "dog", "狐": "fox", "きつね": "fox", "兎": "rabbit", "うさぎ": "rabbit",
    "うさ": "rabbit",
    "ネコ": "cat", "イヌ": "dog", "キツネ": "fox", "ウサギ": "rabbit", "オオカミ": "wolf",
    "クマ": "bear", "ウシ": "cow", "ウマ": "horse", "ウサ": "rabbit", "狼": "wolf", "熊": "bear", "牛": "cow", "馬": "horse", "鳥": "bird",
}  # fmt: skip
_ANIMAL_PART = re.compile(
    "("
    + "|".join(map(re.escape, sorted(ANIMALS, key=len, reverse=True)))
    + ")(?:の)?(耳|みみ|ミミ|尻尾|しっぽ|シッポ)"
)
_BARE_TAIL = re.compile("尻尾|しっぽ|シッポ")
_COLOR_RE = "|".join(sorted(map(re.escape, COLORS), key=len, reverse=True))
_ATTR_RE = "|".join(
    sorted((re.escape(w) for ws in ATTRIBUTES.values() for w in ws), key=len, reverse=True)
)
# 「青い髪」「青色の髪」「青髪」「水色の瞳」
_LENGTH = {"長い": "long", "短い": "short", "ロング": "long", "ショート": "short"}
_LENGTH_RE = "|".join(_LENGTH)
# 長さの語が色と髪の間に入る形(「銀色の長い髪」)も同じ組み立てにする
_COMPOSE = re.compile(rf"({_COLOR_RE})(?:い|色の|色|の)?(?:({_LENGTH_RE})(?:の)?)?({_ATTR_RE})")
_LENGTH_HAIR = re.compile(rf"({_LENGTH_RE})(?:の)?(?:髪の毛|髪|ヘア)")
_COLOR_BEFORE = re.compile(rf"({_COLOR_RE})(?:い|色の|色|の)?$")
_ATTR_OF = {w: name for name, ws in ATTRIBUTES.items() for w in ws}


# {
#   責務: [ TagMatch: 翻訳で得たタグ1件。タグ名・由来の層・元の語・信頼度(0〜1) ]
# }
@dataclass(frozen=True)
class TagMatch:
    tag: str
    source: str
    span: str
    confidence: float


# {
#   責務: [ load_vocab: selected_tags.csv(name列)から、タグ名の集合を読む ]
#   引数: [ path: CSVのパス ]
#   戻り値: [ vocab: タグ名の集合(アンダースコア形式) ]
# }
def load_vocab(path: Path) -> set[str]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["name"] for row in csv.DictReader(handle)}


# {
#   責務: [ load_dictionary: 日本語 -> タグ(複数可)のJSONを読む ]
#   引数: [ path: {"日本語": ["tag", ...]} のJSON ]
#   戻り値: [ table: 日本語 -> タグの並び ]
# }
def load_dictionary(path: Path) -> dict[str, tuple[str, ...]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {unicodedata.normalize("NFKC", k): tuple(v) for k, v in raw.items()}


# {
#   責務: [ fold_kana: カタカナをひらがなに寄せる(表記の揺れを吸収。文字数は変えない) ]
#   引数: [ text: 文字列 ]
#   戻り値: [ folded: ひらがなに寄せた文字列 ]
# }
def fold_kana(text: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in text)


_KANA_ONLY = re.compile(r"^[ぁ-んァ-ヶー]+$")
_KATAKANA = re.compile(r"[ァ-ヶー]")


# {
#   責務: [ _boundary_ok: 辞書の語が、別の語の一部に当たっていないかを確かめる ]
#   処理: [ 1: かな1文字の語は拒否(助詞・語尾に当たる) 2: カタカナだけの語は、前後がカタカナなら拒否(ワンピースのピース等) ]
#   引数: [ original: かなを畳む前の文、start/end: 一致の範囲、word: 辞書の語(畳み後) ]
#   戻り値: [ ok: 採用してよければTrue ]
# }
def _boundary_ok(original: str, start: int, end: int, word: str) -> bool:
    if len(word) == 1 and _KANA_ONLY.match(word):
        return False
    segment = original[start:end]
    if _KATAKANA.fullmatch(segment[:1]) and all(_KATAKANA.fullmatch(c) for c in segment):
        before = original[start - 1] if start else ""
        after = original[end] if end < len(original) else ""
        if (before and _KATAKANA.fullmatch(before)) or (after and _KATAKANA.fullmatch(after)):
            return False
    return True


def _pick(candidates: tuple[str, ...], vocab: set[str] | None) -> str | None:
    for tag in candidates:
        if vocab is None or tag in vocab:
            return tag
    return None


# {
#   責務: [ translate: 日本語の文から、Danbooru系タグの候補を取り出す ]
#   処理: [ 1: NFKCにする 2: 構成規則(色+属性)を適用 3: 固定の対応を適用 4: 辞書を長い語から照合し、構成規則で使った範囲は除く 5: 語彙にあるタグだけ残し、重複を除く ]
#   引数: [ text: 日本語のプロンプト、dictionary: 日本語 -> タグ、vocab: 許すタグ名(省略で制限なし) ]
#   戻り値: [ matches: TagMatchの並び(出現順、重複なし) ]
# }
def translate(
    text: str,
    dictionary: dict[str, tuple[str, ...]] | None = None,
    vocab: set[str] | None = None,
) -> list[TagMatch]:
    sentence = unicodedata.normalize("NFKC", text).lower()
    found: list[tuple[int, TagMatch]] = []
    used = [False] * len(sentence)

    def claim(start: int, end: int) -> bool:
        if any(used[start:end]):
            return False
        for i in range(start, end):
            used[i] = True
        return True

    for match in _COMPOSE.finditer(sentence):
        color, attr = match.group(1), _ATTR_OF[match.group(3)]
        tag = _pick(tuple(f"{c}_{attr}" for c in COLORS[color]), vocab)
        if tag and claim(match.start(), match.end()):
            found.append((match.start(), TagMatch(tag, "compose", match.group(0), 0.95)))
            if match.group(2) and attr == "hair":  # 長さも別のタグとして足す
                length = _pick((f"{_LENGTH[match.group(2)]}_hair",), vocab)
                if length:
                    found.append((match.start(), TagMatch(length, "compose", match.group(2), 0.9)))
    for match in _LENGTH_HAIR.finditer(sentence):
        length = _pick((f"{_LENGTH[match.group(1)]}_hair",), vocab)
        if length and claim(match.start(), match.end()):
            found.append((match.start(), TagMatch(length, "compose", match.group(0), 0.9)))
    last_animal = ""
    for match in _ANIMAL_PART.finditer(sentence):
        part = "ears" if match.group(2) in ("耳", "みみ", "ミミ") else "tail"
        tag = _pick((f"{ANIMALS[match.group(1)]}_{part}",), vocab)
        if tag and claim(match.start(), match.end()):
            last_animal = ANIMALS[match.group(1)]
            found.append((match.start(), TagMatch(tag, "compose", match.group(0), 0.95)))
    if last_animal:  # 「猫耳と尻尾」: 動物の語がない尻尾は、直前の動物のものとする
        for match in _BARE_TAIL.finditer(sentence):
            tag = _pick((f"{last_animal}_tail",), vocab)
            if tag and claim(match.start(), match.end()):
                found.append((match.start(), TagMatch(tag, "compose", match.group(0), 0.85)))
    for word, tags in FIXED.items():
        for match in re.finditer(re.escape(word), sentence):
            tag = _pick(tags, vocab)
            if tag and claim(match.start(), match.end()):
                found.append((match.start(), TagMatch(tag, "fixed", word, 0.9)))
    folded_sentence = fold_kana(sentence)
    folded_table: dict[str, tuple[str, ...]] = {}
    for word, tags in (dictionary or {}).items():  # 表記揺れ(ネコミミ/ねこみみ)は同じ語として束ねる
        key = fold_kana(word)
        folded_table[key] = tuple(dict.fromkeys(folded_table.get(key, ()) + tags))
    for word in sorted(folded_table, key=len, reverse=True):
        for match in re.finditer(re.escape(word), folded_sentence):
            tag = _pick(folded_table[word], vocab)
            if not (tag and _boundary_ok(sentence, match.start(), match.end(), word)):
                continue
            start, span = match.start(), word
            prefix = _COLOR_BEFORE.search(sentence[:start])
            if prefix and not any(used[prefix.start() : start]):
                colored = _pick(tuple(f"{c}_{tag}" for c in COLORS[prefix.group(1)]), vocab)
                if colored:  # 「白いワンピース」->white_dress
                    tag, start, span = colored, prefix.start(), prefix.group(0) + word
            if claim(start, match.end()):
                found.append((start, TagMatch(tag, "dictionary", span, 0.9)))
    result: list[TagMatch] = []
    for _, item in sorted(found, key=lambda pair: pair[0]):
        if all(item.tag != seen.tag for seen in result):
            result.append(item)
    return result
