"""髪の部位ごとの色・塗り方・髪型の取り出しのテスト。"""

from __future__ import annotations

from image_drawer.training.hair_spec import PartSpec, parse_hair_spec


def test_user_example_japanese() -> None:
    spec = parse_hair_spec(
        "前髪が赤色\n後ろ髪が緑色と黄色の組み合わせ\nツインテールのしっぽ部分は青と紫のツートンカラー"
    )
    assert spec.parts == (
        PartSpec("bangs", ("red",), "solid"),
        PartSpec("back_hair", ("green", "yellow"), "mix"),
        PartSpec("tail", ("blue", "purple"), "two_tone", "twintails"),
    )
    assert spec.styles == ("twintails",)


def test_two_parts_in_one_clause() -> None:
    spec = parse_hair_spec("前髪は赤で後ろ髪は緑")
    assert [(p.part, p.colors) for p in spec.parts] == [
        ("bangs", ("red",)),
        ("back_hair", ("green",)),
    ]


def test_english_tags() -> None:
    spec = parse_hair_spec("red bangs, green and yellow back hair, blue and purple two-tone tails")
    assert spec.parts == (
        PartSpec("bangs", ("red",), "solid"),
        PartSpec("back_hair", ("green", "yellow"), "mix"),
        PartSpec("tail", ("blue", "purple"), "two_tone"),
    )


def test_whole_hair_inner_color_and_gradient() -> None:
    assert parse_hair_spec("blue hair").parts == (PartSpec("hair", ("blue",), "solid"),)
    inner = parse_hair_spec("黒髪にインナーカラーはピンク").parts
    assert PartSpec("inner", ("pink",), "solid") in inner
    grad = parse_hair_spec("青から水色のグラデーションの髪").parts
    assert grad == (PartSpec("hair", ("blue", "light_blue"), "gradient"),)


def test_style_without_color_and_unrelated_text() -> None:
    spec = parse_hair_spec("ポニーテール")
    assert spec.styles == ("ponytail",)
    assert spec.parts == ()
    assert parse_hair_spec("a quiet room with red chairs").parts == ()
