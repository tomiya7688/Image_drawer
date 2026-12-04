"""日本語 -> Danbooruタグの翻訳(構成規則・固定対応・辞書)のテスト。"""

from __future__ import annotations

from pathlib import Path

from image_drawer.prompting.ja_tags import load_dictionary, load_vocab, translate

VOCAB = {
    "blue_hair", "red_eyes", "blonde_hair", "aqua_hair", "twintails", "two-tone_hair",
    "colored_inner_hair", "silver_hair", "black_hair", "school_uniform",
}  # fmt: skip
DICTIONARY = {
    "ツインテール": ("twintails",),
    "制服": ("school_uniform",),
    "ツインテ": ("twintails",),
}


def _tags(text: str, vocab: set[str] | None = VOCAB) -> list[str]:
    return [m.tag for m in translate(text, DICTIONARY, vocab)]


def test_compose_color_and_attribute_variants() -> None:
    assert _tags("青い髪") == ["blue_hair"]
    assert _tags("青髪") == ["blue_hair"]
    assert _tags("赤色の瞳") == ["red_eyes"]
    assert _tags("金髪") == ["blonde_hair"]
    assert _tags("水色の髪") == ["aqua_hair"]


def test_user_example_sentence() -> None:
    tags = _tags("青い髪のツインテールの少女、赤い目、制服")
    assert tags == ["blue_hair", "twintails", "red_eyes", "school_uniform"]


def test_fixed_words_and_dictionary_longest_match() -> None:
    assert "two-tone_hair" in _tags("青と紫のツートンカラー")
    assert "colored_inner_hair" in _tags("インナーカラー")
    assert _tags("ツインテ") == ["twintails"]  # 短い語に分割されない


def test_kana_variants_share_one_entry() -> None:
    table = {"ネコミミ": ("cat_ears",), "ねこ": ("cat",)}
    assert [m.tag for m in translate("ねこみみ", table, None)] == ["cat_ears"]
    assert [m.tag for m in translate("ネコ", table, None)] == ["cat"]


def test_vocab_filters_unknown_tags_and_none_means_unrestricted() -> None:
    assert _tags("緑の髪") == []  # green_hairは語彙にない
    assert _tags("緑の髪", None) == ["green_hair"]


def test_load_vocab_and_dictionary(tmp_path: Path) -> None:
    csv_path = tmp_path / "selected_tags.csv"
    csv_path.write_text(
        "tag_id,name,category,count\n1,blue_hair,0,10\n2,twintails,0,5\n", encoding="utf-8"
    )
    assert load_vocab(csv_path) == {"blue_hair", "twintails"}
    json_path = tmp_path / "dict.json"
    json_path.write_text('{"ツインテール": ["twintails"]}', encoding="utf-8")
    assert load_dictionary(json_path) == {"ツインテール": ("twintails",)}


def test_katakana_inside_longer_word_and_single_kana_are_rejected() -> None:
    table = {"ピース": ("v",), "ガ": ("moth",), "ワンピース": ("dress",)}
    assert [m.tag for m in translate("ワンピース", table, None)] == ["dress"]
    assert [m.tag for m in translate("ピース", table, None)] == ["v"]
    assert translate("猫が座る", table, None) == []  # 助詞の「が」は蛾にならない


def test_animal_parts_and_color_before_noun() -> None:
    vocab = {"cat_ears", "fox_tail", "white_dress", "dress"}
    table = {"ワンピース": ("dress",)}
    assert [m.tag for m in translate("猫の耳", table, vocab)] == ["cat_ears"]
    assert [m.tag for m in translate("狐のしっぽ", table, vocab)] == ["fox_tail"]
    assert [m.tag for m in translate("白いワンピース", table, vocab)] == ["white_dress"]


def test_length_word_between_color_and_hair() -> None:
    vocab = VOCAB | {"long_hair", "short_hair", "cat_ears", "cat_tail", "rabbit_ears"}
    assert _tags("銀色の長い髪", vocab) == ["silver_hair", "long_hair"]
    assert _tags("短い髪", vocab) == ["short_hair"]


def test_katakana_animal_and_bare_tail_follow_the_animal() -> None:
    vocab = VOCAB | {"cat_ears", "cat_tail", "rabbit_ears"}
    assert _tags("ウサギの耳", vocab) == ["rabbit_ears"]
    assert _tags("猫耳と尻尾", vocab) == ["cat_ears", "cat_tail"]
