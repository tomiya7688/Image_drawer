"""プロンプトを「タグ」と「文」に分け、それぞれ適した方法でDanbooru系タグへ解決する。

分け方: コンマ・改行・読点で区切り、各区切りを (タグらしい短い語句 / 文) に分類する。重みの括弧は外す。
解決の順(確かなものから): 語彙の一致 -> 英語の別名 -> 日本語(構成規則・辞書) -> 意味検索(索引があれば)。
タグらしい語句は区切り全体を、文は文中の語句(n-gram・助詞で切った塊)を解決する。確定できない語は捨てる。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from image_drawer.prompting.ja_tags import translate
from image_drawer.prompting.semantic_tags import SemanticTagIndex

_CJK = re.compile(r"[぀-ヿ一-鿿]")
_WEIGHT = re.compile(r":\s*-?\d+(?:\.\d+)?")
_BRACKETS = re.compile(r"[()\[\]{}]")
_LORA = re.compile(r"<[^>]*>")
_SPLIT = re.compile(r"[,，、\n]+")
_SENTENCE_JA = re.compile(r"[がをにでとはへも]|ている|いる|する|した|です|ます|てる|だ$")
_PARTICLES = re.compile(r"[がをにでとはへもやの]|ている|している|いる|する|した|です|ます")
# 英語の色語 -> 髪・目の色の候補(語彙にある最初のものを採る。金・黄は髪ならblonde、目ならyellow)
COLOR_EN: dict[str, tuple[str, ...]] = {
    "blue": ("blue",), "red": ("red",), "pink": ("pink",), "green": ("green",), "purple": ("purple",),
    "violet": ("purple",), "brown": ("brown",), "black": ("black",), "white": ("white",),
    "grey": ("grey",), "gray": ("grey",), "orange": ("orange",), "aqua": ("aqua",),
    "silver": ("silver", "grey"), "blonde": ("blonde",), "blond": ("blonde",),
    "golden": ("blonde", "yellow"), "gold": ("blonde", "yellow"), "yellow": ("blonde", "yellow"),
}  # fmt: skip
LENGTHS_EN = {"long", "short", "medium"}
# 人数などの構造語(別名表にない一般語)
STRUCTURE_ALIASES = {
    "girl": "1girl",
    "woman": "1girl",
    "lady": "1girl",
    "boy": "1boy",
    "man": "1boy",
}
_NUMBERS = {
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
}
_COUNT_RE = re.compile(r"^(" + "|".join(_NUMBERS) + r") (girls|boys)$")


# {
#   責務: [ _stems: 1語の英語の活用形から、原形の候補を作る(smiling -> smile / smil、runs -> run) ]
#   引数: [ key: 正規化済みの語句 ]
#   戻り値: [ stems: 原形の候補(複数語・短すぎる語は空) ]
# }
def _stems(key: str) -> list[str]:
    if " " in key or len(key) < 5:
        return []
    out: list[str] = []
    if key.endswith("ing"):
        base = key[:-3]
        out += [base + "e", base]
        if len(base) > 2 and base[-1] == base[-2]:
            out.append(base[:-1])
    elif key.endswith("ed"):
        out += [key[:-1], key[:-2]]
    elif key.endswith("s") and not key.endswith("ss"):
        out.append(key[:-1])
    return out


_STOP_EN = {
    "a",
    "an",
    "the",
    "with",
    "and",
    "is",
    "are",
    "in",
    "on",
    "of",
    "at",
    "to",
    "her",
    "his",
}


# {
#   責務: [ Segment: 区切り1件。本文と、tag(短い語句)かsentence(文)かの種別 ]
# }
@dataclass(frozen=True)
class Segment:
    text: str
    kind: str


# {
#   責務: [ Resolution: 解決で得たタグ1件。タグ名・由来・信頼度(0〜1)・元の語句 ]
# }
@dataclass(frozen=True)
class Resolution:
    tag: str
    source: str
    confidence: float
    span: str


# {
#   責務: [ normalize_key: タグ照合用に、NFKC・小文字・下線→空白・空白の畳み込みをする ]
# }
def normalize_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).lower().replace("_", " ").split())


# {
#   責務: [ split_prompt: プロンプトを区切り、各区切りをタグらしい語句か文かに分類する ]
#   処理: [ 1: LoRA記法と重み・括弧を除く 2: コンマ・読点・改行で区切る 3: 日本語は助詞・活用を含むか、英語は5語以上か不要語を含めば文 ]
#   引数: [ text: プロンプト ]
#   戻り値: [ segments: Segmentの並び(空の区切りは除く) ]
# }
def split_prompt(text: str) -> list[Segment]:
    cleaned = _BRACKETS.sub(" ", _WEIGHT.sub("", _LORA.sub(" ", text)))
    result: list[Segment] = []
    for raw in _SPLIT.split(unicodedata.normalize("NFKC", cleaned)):
        part = " ".join(raw.split())
        if not part:
            continue
        if _CJK.search(part):
            sentence = bool(_SENTENCE_JA.search(part)) or len(part) > 10
        else:
            words = part.lower().replace("_", " ").split()
            sentence = len(words) > 4 or bool(_STOP_EN & set(words))
        result.append(Segment(part, "sentence" if sentence else "tag"))
    return result


# {
#   責務: [ TagResolver: 語彙・別名・日本語辞書・意味検索を組み合わせてタグを解決する ]
#   フィールド: [ _by_key: 正規化した語 -> タグ、_alias: 別名 -> タグ、_ja: 日本語辞書、_index: 意味検索の索引(任意) ]
# }
class TagResolver:
    def __init__(
        self,
        vocab: set[str],
        aliases: dict[str, str] | None = None,
        ja_dictionary: dict[str, tuple[str, ...]] | None = None,
        index: SemanticTagIndex | None = None,
        threshold: float = 0.8,
        margin: float = 0.02,
    ) -> None:
        self._vocab = vocab
        self._by_key = {normalize_key(tag): tag for tag in vocab}
        merged = {**STRUCTURE_ALIASES, **(aliases or {})}
        self._alias = {normalize_key(a): t for a, t in merged.items() if t in vocab}
        self._ja = ja_dictionary or {}
        self._index = index
        self._threshold, self._margin = threshold, margin

    def _exact(self, phrase: str) -> Resolution | None:
        key = normalize_key(phrase)
        if key in self._by_key:
            return Resolution(self._by_key[key], "vocab", 1.0, phrase)
        if key in self._alias:
            return Resolution(self._alias[key], "alias", 0.95, phrase)
        counted = _COUNT_RE.match(key)
        if counted:  # 「two girls」->2girls
            tag = f"{_NUMBERS[counted.group(1)]}{counted.group(2)}"
            if tag in self._vocab:
                return Resolution(tag, "compose", 0.95, phrase)
        for stem in _stems(key):  # 活用形(smiling, smiles)を原形で照合する
            if stem in self._by_key:
                return Resolution(self._by_key[stem], "lemma", 0.9, phrase)
        return None

    def _semantic(self, phrase: str) -> Resolution | None:
        if self._index is None or not phrase.strip():
            return None
        found = self._index.best(phrase, self._threshold, self._margin)
        if found is None or found.tag not in self._vocab:
            return None
        return Resolution(found.tag, "semantic", found.score, phrase)

    def _japanese(self, text: str) -> tuple[list[Resolution], str]:
        matches = translate(text, self._ja, self._vocab)
        leftover = text
        for match in matches:
            leftover = leftover.replace(match.span, " ", 1)
        return [Resolution(m.tag, m.source, m.confidence, m.span) for m in matches], leftover

    def _chunks(self, text: str) -> list[str]:
        if _CJK.search(text):
            return [c.strip() for c in _PARTICLES.split(text) if len(c.strip()) >= 2]
        return []

    def _english_compose(self, words: list[str]) -> tuple[list[Resolution], set[int]]:
        """「long black hair」「yellow eyes」を、長さ・色 + hair/eyes のタグへ組み立てる。使った語の位置も返す。"""
        out: list[Resolution] = []
        claimed: set[int] = set()
        for i, word in enumerate(words):
            if word not in ("hair", "eyes"):
                continue
            j = i - 1
            while (
                j >= 0
                and i - j <= 4
                and (words[j] in COLOR_EN or words[j] in LENGTHS_EN or words[j] in ("and", "very"))
            ):
                j -= 1
            for k in range(j + 1, i):
                if k in claimed:
                    continue
                name = words[k]
                candidates: tuple[str, ...] = ()
                if name in COLOR_EN:
                    candidates = tuple(f"{c}_{word}" for c in COLOR_EN[name])
                elif name in LENGTHS_EN and word == "hair":
                    very = k > 0 and words[k - 1] == "very"
                    candidates = (f"very_{name}_hair" if very else f"{name}_hair",)
                tag = next((t for t in candidates if t in self._vocab), None)
                if tag:
                    out.append(Resolution(tag, "compose", 0.95, " ".join(words[j + 1 : i + 1])))
                    claimed.update({k, i})
        return out, claimed

    def _english_sentence(self, text: str) -> list[Resolution]:
        all_words = normalize_key(text).split()
        composed, claimed = self._english_compose(all_words)
        out: list[Resolution] = list(composed)
        free = [i not in claimed for i in range(len(all_words))]
        content = [i for i, w in enumerate(all_words) if w not in _STOP_EN]
        for i in range(
            len(all_words)
        ):  # 不要語は、n-gramの途中でも飛ばして照合する(「holding a sword」)
            if all_words[i] in _STOP_EN:
                free[i] = free[i] and False
        position = {idx: n for n, idx in enumerate(content)}
        words = [all_words[i] for i in content]
        taken = [not free[i] for i in content]
        for size in (3, 2, 1):  # 1段階目: 完全一致・別名だけ(長い句から。確かなものを先に確定)
            for n in range(len(words) - size + 1):
                if any(taken[n : n + size]):
                    continue
                hit = self._exact(" ".join(words[n : n + size]))
                if hit:
                    out.append(hit)
                    taken[n : n + size] = [True] * size
        for n, word in enumerate(words):  # 色の語の直後に確定したタグがあれば {色}_{タグ} にする
            if word in COLOR_EN and not taken[n] and n + 1 < len(words):
                follow = next(
                    (o for o in out if o.span == words[n + 1] and o.source in ("vocab", "alias")),
                    None,
                )
                combined = (
                    next(
                        (
                            f"{c}_{follow.tag}"
                            for c in COLOR_EN[word]
                            if f"{c}_{follow.tag}" in self._vocab
                        ),
                        None,
                    )
                    if follow
                    else None
                )
                if combined:
                    out = [o for o in out if o is not follow] + [
                        Resolution(combined, "compose", 0.9, f"{word} {follow.span}")
                    ]
                    taken[n] = True
        n = 0
        while n < len(words):  # 2段階目: 残った連続語を意味検索(2語以内の塊、だめなら1語ずつ)
            if taken[n]:
                n += 1
                continue
            run_end = n
            while run_end < len(words) and not taken[run_end]:
                run_end += 1
            m = n
            while m < run_end:  # 連続語の中を左から、3語・2語・1語の窓で意味検索する
                for size in (3, 2, 1):
                    if m + size > run_end:
                        continue
                    hit = self._semantic(" ".join(words[m : m + size]))
                    if hit:
                        out.append(hit)
                        m += size
                        break
                else:
                    m += 1
            n = run_end
        del position
        return out

    # {
    #   責務: [ resolve: プロンプトをタグへ解決する ]
    #   処理: [ 1: 区切りと種別に分ける 2: タグらしい語句は完全一致→別名→日本語→意味検索 3: 文は日本語を翻訳して残りの塊を、英語はn-gramを解決 4: 重複を除く ]
    #   引数: [ text: プロンプト ]
    #   戻り値: [ resolutions: Resolutionの並び(出現順、重複なし) ]
    # }
    def resolve(self, text: str) -> list[Resolution]:
        found: list[Resolution] = []
        for seg in split_prompt(text):
            if seg.kind == "tag":
                hit = self._exact(seg.text)
                if hit:
                    found.append(hit)
                    continue
                if _CJK.search(seg.text):
                    translated, leftover = self._japanese(seg.text)
                    found += translated
                    if translated:
                        continue
                if not _CJK.search(seg.text):
                    composed, claimed = self._english_compose(normalize_key(seg.text).split())
                    if composed and len(claimed) == len(normalize_key(seg.text).split()):
                        found += composed
                        continue
                hit = self._semantic(seg.text)
                if hit:
                    found.append(hit)
            elif _CJK.search(seg.text):
                translated, leftover = self._japanese(seg.text)
                found += translated
                for chunk in self._chunks(leftover):
                    hit = self._exact(chunk) or self._semantic(chunk)
                    if hit:
                        found.append(hit)
            else:
                found += self._english_sentence(seg.text)
        unique: list[Resolution] = []
        for item in found:
            if all(item.tag != seen.tag for seen in unique):
                unique.append(item)
        return self._combine_holding(unique)

    # {
    #   責務: [ _combine_holding: holding と物のタグが並んだら holding_物 に統合する(剣を持つ -> holding_sword) ]
    #   引数: [ items: 解決済みのResolution ]
    #   戻り値: [ items: 統合後(統合できた物と holding は除く) ]
    # }
    def _combine_holding(self, items: list[Resolution]) -> list[Resolution]:
        if not any(i.tag == "holding" for i in items):
            return items
        merged = [i for i in items if i.tag != "holding" or i.source == "vocab"]
        extra: list[Resolution] = []
        for item in items:
            combined = f"holding_{item.tag}"
            if item.tag != "holding" and combined in self._vocab:
                extra.append(Resolution(combined, "compose", 0.9, item.span))
                merged = [m for m in merged if m.tag != item.tag]
        if extra:
            merged = [m for m in merged if m.tag != "holding"] + extra
        return merged
