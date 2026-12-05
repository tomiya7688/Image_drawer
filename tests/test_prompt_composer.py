"""Captionとタグを自然言語へ統合し、矛盾やメタタグは保留する。"""

from __future__ import annotations

import json

from image_drawer.prompting.core import VisionResponse, parse_scene
from image_drawer.prompting.prompt_composer import PromptComposer
from image_drawer.prompting.tagging import TagFormatter, TagNormalizer


def test_composer_uses_tag_hints_without_repeating_subject():
    scene = parse_scene(
        VisionResponse(
            json.dumps(
                {
                    "summary": "青い髪の女の子",
                    "short_prompt": "青い髪の女の子",
                    "standard_prompt": "青い髪の女の子",
                    "detailed_prompt": "青い髪の女の子",
                },
                ensure_ascii=False,
            )
        )
    )
    raw = TagNormalizer().normalize(
        {
            "general": {
                "blue_hair": 0.97,
                "red_hair": 0.98,
                "smile": 0.94,
                "unknown_item": 0.99,
            },
            "style": {"anime_style": 0.99},
            "rating": {"explicit": 0.99},
        }
    )
    result = PromptComposer().compose(scene, TagFormatter().format(raw), 0)
    assert result.text == "青い髪の女の子、笑顔"
    assert "blue_hair" in result.included
    assert "smile" in result.included
    assert ("red_hair", "conflicts_with_caption") in result.withheld
    assert ("unknown_item", "not_mapped_to_natural_japanese") in result.withheld
    assert ("anime_style", "excluded_category") in result.withheld
    assert "explicit" not in result.text


def test_low_confidence_and_excluded_categories_do_not_enter_prose():
    scene = parse_scene(
        VisionResponse(
            json.dumps(
                {
                    "summary": "An apple",
                    "standard_prompt": "An apple",
                    "detailed_prompt": "An apple",
                }
            )
        )
    )
    raw = TagNormalizer(min_confidence=0).normalize(
        {
            "general": {"blue_dress": 0.2, "sky": 0.9},
            "copyright": {"fictional_series": 0.99},
        }
    )
    result = PromptComposer().compose(scene, TagFormatter().format(raw), 5)
    assert result.text == "An apple; sky"
    assert ("blue_dress", "low_confidence") in result.withheld
    assert ("fictional_series", "excluded_category") in result.withheld


# 英単語の一部(whisky内のsky、flying内のlying)は一致とみなさない。複数形は一致とする。
def test_english_tags_match_whole_words_only():
    scene = parse_scene(
        VisionResponse(
            json.dumps(
                {
                    "summary": "whisky bottle, apples and a flying bird",
                    "short_prompt": "whisky bottle, apples and a flying bird",
                    "standard_prompt": "whisky bottle, apples and a flying bird",
                    "detailed_prompt": "whisky bottle, apples and a flying bird",
                }
            )
        )
    )
    raw = TagNormalizer().normalize({"general": {"sky": 0.97, "apple": 0.96, "standing": 0.95}})
    result = PromptComposer().compose(scene, TagFormatter().format(raw), 0)
    assert result.text == "whisky bottle, apples and a flying bird; sky; standing"


# 低信頼で保留した語と同じ語が後に高信頼で現れた場合は、後の候補を採用する。
def test_low_confidence_tag_does_not_suppress_later_candidate():
    scene = parse_scene(
        VisionResponse(
            json.dumps(
                {
                    "summary": "An apple",
                    "short_prompt": "An apple",
                    "standard_prompt": "An apple",
                    "detailed_prompt": "An apple",
                }
            )
        )
    )
    raw = TagNormalizer(min_confidence=0).normalize(
        {"general": {"sky": 0.4}, "background": {"sky": 0.99}}
    )
    result = PromptComposer().compose(scene, TagFormatter().format(raw), 0)
    assert result.text == "An apple; sky"
    assert result.included == ("sky",)


# 下線を持つ顔文字は、Formatterと同じ表記で許可を調べて本文へ残す。
def test_emoticon_tags_allowed_by_formatter_are_kept():
    scene = parse_scene(
        VisionResponse(
            json.dumps(
                {
                    "summary": "A girl",
                    "short_prompt": "A girl",
                    "standard_prompt": "A girl",
                    "detailed_prompt": "A girl",
                }
            )
        )
    )
    raw = TagNormalizer().normalize({"general": {"o_o": 0.99, "^_^": 0.98}})
    result = PromptComposer().compose(scene, TagFormatter().format(raw), 0)
    assert "o_o" in result.text and "^_^" in result.text
    assert not [r for r in result.withheld if r[1] == "filtered_by_formatter"]
