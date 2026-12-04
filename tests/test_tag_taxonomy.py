"""タグの区分分けと、区分つきPromptBuilder v3のテスト。"""

from __future__ import annotations

import pytest

from image_drawer.dataset.ingest import build_prompt_v3, prompt_builder_version
from image_drawer.prompting.tag_taxonomy import classify_tag
from image_drawer.prompting.tagging import TagNormalizer


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("1girl", "person"),
        ("long_hair", "hair"),
        ("two_side_up", "hair"),
        ("blue_eyes", "face"),
        ("flat_chest", "body"),
        ("mature_female", "body"),
        ("school_uniform", "clothes"),
        ("hair_ribbon", "clothes"),  # 髪の小物は髪ではなく服装
        ("hairband", "clothes"),  # 部分文字列「hair」で髪にしない
        ("smile", "expression"),
        ("looking_at_viewer", "expression"),
        ("standing", "pose"),
        ("upper_body", "composition"),
        ("from_above", "camera"),
        ("depth_of_field", "camera"),
        ("castle", "building"),
        ("white_background", "background"),
        ("night", "situation"),
        ("pixel_art", "style"),
        ("watercolor_(medium)", "style"),
        ("artist_name", "meta"),
        ("sword", "general"),  # どの区分にも当たらなければgeneral
    ],
)
def test_classify_tag(label: str, expected: str) -> None:
    assert classify_tag(label) == expected


def test_normalizer_uses_taxonomy_and_respects_overrides() -> None:
    plain = TagNormalizer()
    assert plain.classify("long_hair", "general") == "hair"
    assert plain.classify("hatsune_miku", "character") == "character"  # 出典の区分は保つ
    assert (
        TagNormalizer(category_overrides={"long_hair": "style"}).classify("long_hair", "general")
        == "style"
    )
    assert plain.config_fingerprint != TagNormalizer(min_confidence=0.5).config_fingerprint


def test_build_prompt_v3_orders_categories_and_caps_each() -> None:
    def tag(label: str, category: str, confidence: float, in_prompt: bool = True) -> dict:
        return {
            "label": label,
            "category": category,
            "confidence": confidence,
            "in_prompt": in_prompt,
        }

    tags = [
        tag("standing", "pose", 0.9),
        tag("long hair", "hair", 0.8),
        tag("1girl", "person", 0.99),
        *[tag(f"clothes {i}", "clothes", 0.5 + i / 100) for i in range(6)],
        tag("watermark", "meta", 0.9, in_prompt=False),
    ]
    prompt = build_prompt_v3("白い服の少女", tags)
    assert prompt.startswith("白い服の少女。人物: 1girl。髪: long hair。服装: clothes 5")
    assert prompt.count("clothes ") == 4  # 1つの区分は4個まで
    assert prompt.index("服装") < prompt.index("ポーズ")
    assert "watermark" not in prompt


def test_builder_version_is_v3_only_for_categorized_taggers() -> None:
    class Categorized:
        categorized_tags = True

    assert prompt_builder_version(object(), Categorized()) == "prompt-builder-v3"
    assert prompt_builder_version(object(), object()) == "prompt-builder-v1"
