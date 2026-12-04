"""プロンプトのタグ/文の分離と、意味検索を含むタグ解決のテスト(埋め込みは決定的な偽物)。"""

from __future__ import annotations

import numpy as np

from image_drawer.prompting.semantic_tags import SemanticTagIndex
from image_drawer.prompting.tag_resolver import TagResolver, normalize_key, split_prompt

# 意味のまとまり(概念)。同じ概念の語は同じ方向のベクトルになる
CONCEPTS = [
    ("glasses", "spectacles", "eyeglasses", "メガネ", "眼鏡"),
    ("ponytail", "pony tail", "horse tail"),
    ("smile", "grin", "笑顔"),
    ("blue hair", "blue_hair"),
]


class FakeEmbedder:
    """概念の語を含む文は概念の方向、無関係な文は直交する疎なベクトルにする。"""

    def embed(self, texts: list[str]) -> np.ndarray:
        rows = np.zeros((len(texts), len(CONCEPTS) + 64), dtype=np.float32)
        for i, text in enumerate(texts):
            key = normalize_key(text)
            hit = [
                c for c, group in enumerate(CONCEPTS) if key in {normalize_key(w) for w in group}
            ]
            if hit:
                rows[i, hit[0]] = 1.0
            else:
                rows[i, len(CONCEPTS) + sum(map(ord, key)) % 64] = 1.0
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)


VOCAB = {"glasses", "ponytail", "smile", "blue_hair", "1girl", "hair_between_eyes"}


def _resolver(with_index: bool = True) -> TagResolver:
    entries = {t: [t.replace("_", " ")] for t in VOCAB}
    entries["glasses"] += ["eyeglasses", "メガネ"]
    entries["ponytail"] += ["pony tail"]
    entries["smile"] += ["笑顔"]
    index = SemanticTagIndex(FakeEmbedder(), entries) if with_index else None
    return TagResolver(
        VOCAB,
        aliases={"gold hair": "blue_hair", "shoulder-length": "smile"},
        ja_dictionary={"少女": ("1girl",)},
        index=index,
        threshold=0.9,
    )


def _tags(text: str, with_index: bool = True) -> list[str]:
    return [r.tag for r in _resolver(with_index).resolve(text)]


def test_split_distinguishes_tags_and_sentences() -> None:
    kinds = {
        s.text: s.kind
        for s in split_prompt("1girl, (blue hair:1.2), a girl with glasses, 眼鏡をかけた少女、笑顔")
    }
    assert kinds == {
        "1girl": "tag",
        "blue hair": "tag",
        "a girl with glasses": "sentence",
        "眼鏡をかけた少女": "sentence",
        "笑顔": "tag",
    }


def test_exact_underscore_and_weights() -> None:
    assert _tags("(blue_hair:1.3), Ponytail") == ["blue_hair", "ponytail"]


def test_english_synonym_maps_to_same_tag() -> None:
    assert _tags("spectacles") == ["glasses"]
    assert _tags("horse tail") == ["ponytail"]
    assert _tags("grin, eyeglasses") == ["smile", "glasses"]
    assert _tags("spectacles", with_index=False) == []  # 索引が無ければ確定しない


def test_alias_and_sentence_resolution() -> None:
    assert _tags("gold hair") == ["blue_hair"]
    assert set(_tags("a girl wearing spectacles with a pony tail")) == {
        "1girl",
        "glasses",
        "ponytail",
    }


def test_japanese_sentence_uses_dictionary_then_semantic_chunks() -> None:
    assert set(_tags("メガネをかけた少女")) == {"1girl", "glasses"}


def test_english_compose_hair_and_eyes() -> None:
    vocab = {"blue_eyes", "blonde_hair", "long_hair", "black_hair", "very_long_hair"}
    resolver = TagResolver(vocab)
    assert {r.tag for r in resolver.resolve("long black hair")} == {"long_hair", "black_hair"}
    assert {r.tag for r in resolver.resolve("a girl with golden hair and blue eyes")} == {
        "blonde_hair",
        "blue_eyes",
    }
    assert {r.tag for r in resolver.resolve("very long hair")} == {"very_long_hair"}


def test_unknown_text_is_dropped() -> None:
    assert _tags("purple elephant dancing", with_index=True) == []


def test_holding_is_merged_with_the_object() -> None:
    vocab = {"holding", "umbrella", "holding_umbrella", "sword"}
    resolver = TagResolver(
        vocab, ja_dictionary={"傘": ("umbrella",), "持つ": ("holding",), "持っ": ("holding",)}
    )
    assert [r.tag for r in resolver.resolve("傘を持つ")] == ["holding_umbrella"]
    assert [r.tag for r in resolver.resolve("sword")] == ["sword"]


def test_english_color_before_resolved_tag() -> None:
    resolver = TagResolver({"dress", "white_dress", "red_ribbon", "ribbon"})
    assert [r.tag for r in resolver.resolve("a white dress, red ribbon")] == [
        "white_dress",
        "red_ribbon",
    ]


def test_factory_builds_resolver_from_bundled_data(tmp_path) -> None:
    from image_drawer.prompting.resolver_factory import build_resolver

    csv_path = tmp_path / "selected_tags.csv"
    rows = [
        "tag_id,name,category,count",
        "1,blue_hair,0,9",
        "2,twintails,0,9",
        "3,1girl,0,9",
        "4,glasses,0,9",
    ]
    csv_path.write_text(chr(10).join(rows) + chr(10), encoding="utf-8")
    resolver = build_resolver([csv_path])
    tags = {r.tag for r in resolver.resolve("青い髪のツインテールの少女、眼鏡")}
    assert tags == {"blue_hair", "twintails", "1girl", "glasses"}


def test_count_words_and_inflections_resolve_to_base_tags() -> None:
    resolver = TagResolver({"2girls", "smile", "crying", "glasses"}, ja_dictionary={})
    assert [r.tag for r in resolver.resolve("two girls")] == ["2girls"]
    assert [r.tag for r in resolver.resolve("smiling")] == ["smile"]
    assert [r.tag for r in resolver.resolve("cryings")] == ["crying"]
    assert [r.tag for r in resolver.resolve("dog")] == []  # 語彙にない語は作らない
