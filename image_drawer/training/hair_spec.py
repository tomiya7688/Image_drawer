"""髪を部位に分け、部位ごとの色と塗り方、髪型を指示から取り出す。

「前髪が赤色」「後ろ髪が緑色と黄色の組み合わせ」「ツインテールのしっぽ部分は青と紫のツートンカラー」のように、
髪は部位ごとに色や描き方が違う。袋(bag)ではなく、部位 -> (色の並び, 塗り方)に結び付けて取り出す。
色は色鉛筆24色の代表色(pencil_colors)で表す。描画側は部位ごとの層に塗り分けられるので、
指定はそのまま層への塗りの指示になる。日本語と英語(タグ形式)に対応する。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from image_drawer.training.pencil_colors import color_spans

# 部位名 -> 語(長い語を先に照合する)
PARTS: dict[str, tuple[str, ...]] = {
    "bangs": ("前髪", "bangs", "bang", "fringe"),
    "back_hair": ("後ろ髪", "後髪", "back hair"),
    "side_hair": ("横髪", "側髪", "サイドヘア", "sidelocks", "sidelock", "side hair"),
    "inner": ("インナーカラー", "インナー", "inner color", "inner colour", "inner hair"),
    "tips": ("毛先", "髪先", "tips", "tip", "ends"),
    "roots": ("根元", "roots", "root"),
    "ahoge": ("アホ毛", "ahoge"),
    "tail": ("しっぽ", "シッポ", "尻尾", "tails", "tail"),
    "highlights": ("メッシュ", "ハイライト", "highlights", "streaks", "streaked"),
}
# 髪型名 -> 語
STYLES: dict[str, tuple[str, ...]] = {
    "twintails": ("ツインテール", "ツインテ", "twintails", "twintail", "twin tails", "pigtails"),
    "side_ponytail": ("サイドテール", "side ponytail"),
    "ponytail": ("ポニーテール", "ポニテ", "ponytail"),
    "braid": ("三つ編み", "編み込み", "braids", "braid"),
    "bob": ("ボブ", "bob cut"),
    "long": ("ロング", "long hair"),
    "short": ("ショート", "short hair"),
    "bun": ("お団子", "hair bun", "bun"),
    "drill": ("縦ロール", "drill hair", "drills"),
    "wavy": ("ウェーブ", "wavy hair"),
    "straight": ("ストレート", "straight hair"),
    "hime": ("姫カット", "hime cut"),
}
# 塗り方 -> 語
MODES: dict[str, tuple[str, ...]] = {
    "two_tone": ("ツートン", "2トーン", "二色", "two-tone", "two tone", "twotone", "bicolor"),
    "gradient": ("グラデーション", "グラデ", "gradient", "ombre", "オンブレ"),
    "mix": ("組み合わせ", "ミックス", "混ぜ", "multicolored", "multi-colored", "mixed"),
}
_WHOLE_RE = re.compile(r"髪|ヘア|(?<![a-z])hair(?![a-z])")


def _compile(table: dict[str, tuple[str, ...]]) -> re.Pattern[str]:
    words = sorted({w for group in table.values() for w in group}, key=len, reverse=True)
    return re.compile(
        "|".join(
            (r"(?<![a-z])" + re.escape(w) + r"(?![a-z])") if w.isascii() else re.escape(w)
            for w in words
        )
    )


_PART_RE, _STYLE_RE, _MODE_RE = _compile(PARTS), _compile(STYLES), _compile(MODES)
_PART_OF = {w: name for name, group in PARTS.items() for w in group}
_STYLE_OF = {w: name for name, group in STYLES.items() for w in group}
_MODE_OF = {w: name for name, group in MODES.items() for w in group}
_SPLIT = re.compile(r"[,、。;\n/]+")
_CJK = re.compile(r"[぀-ヿ一-鿿]")


# {
#   責務: [ PartSpec: 髪の1部位の指示。部位名・色の並び・塗り方・その部位が属する髪型 ]
#   フィールド: [ part: 部位名(全体はhair)、colors: 代表色の名前の並び、mode: solid/two_tone/gradient/mix/streaks、style: 髪型(無ければNone) ]
# }
@dataclass(frozen=True)
class PartSpec:
    part: str
    colors: tuple[str, ...]
    mode: str
    style: str | None = None


# {
#   責務: [ HairSpec: 髪全体の指示。部位ごとの指示と、現れた髪型の一覧 ]
# }
@dataclass(frozen=True)
class HairSpec:
    parts: tuple[PartSpec, ...]
    styles: tuple[str, ...]


def _segments(clause: str) -> list[tuple[str, str]]:
    """節を部位ごとの断片に分ける。日本語は部位の後ろ、英語は部位の前の色を、その部位の色とする。"""
    matches = list(_PART_RE.finditer(clause))
    if not matches:
        return [("hair", clause)] if _WHOLE_RE.search(clause) else []
    japanese = bool(_CJK.search(clause))
    pieces: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        if japanese:
            end = matches[i + 1].start() if i + 1 < len(matches) else len(clause)
            piece = clause[m.start() : end]
        else:
            start = matches[i - 1].end() if i else 0
            piece = clause[start : m.end()]
        pieces.append((_PART_OF[m.group(0)], piece))
    return pieces


# {
#   責務: [ parse_hair_spec: 指示文から、部位ごとの色・塗り方と髪型を取り出す ]
#   処理: [ 1: NFKCにして節に分ける 2: 節を部位ごとの断片に分ける 3: 断片の色・塗り方・髪型を拾う 4: 色が複数なら塗り方は既定でmix、1色ならsolid ]
#   引数: [ text: プロンプト ]
#   戻り値: [ spec: HairSpec。髪に関する語が無ければ空 ]
# }
def parse_hair_spec(text: str) -> HairSpec:
    parts: list[PartSpec] = []
    styles: list[str] = []
    for clause in _SPLIT.split(unicodedata.normalize("NFKC", text).lower()):
        clause_styles = [_STYLE_OF[m.group(0)] for m in _STYLE_RE.finditer(clause)]
        styles += [s for s in clause_styles if s not in styles]
        for part, piece in _segments(clause):
            colors: list[str] = []
            for _, _, name in color_spans(piece):
                if name not in colors:
                    colors.append(name)
            mode_match = _MODE_RE.search(piece)
            mode = _MODE_OF[mode_match.group(0)] if mode_match else None
            if part == "highlights":
                mode = mode or "streaks"
            if mode is None:
                mode = "solid" if len(colors) <= 1 else "mix"
            style = clause_styles[0] if clause_styles else None
            if colors or mode_match or style or part != "hair":
                parts.append(PartSpec(part, tuple(colors), mode, style))
    return HairSpec(tuple(parts), tuple(styles))
