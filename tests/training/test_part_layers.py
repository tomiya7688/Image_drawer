"""髪の部位層の計画と、許す色番号の絞り込みのテスト。"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from image_drawer.drawing.palette import PALETTE  # noqa: E402
from image_drawer.training.hair_spec import parse_hair_spec  # noqa: E402
from image_drawer.training.part_layers import plan_hair_layers  # noqa: E402
from image_drawer.training.pencil_colors import ANCHORS, palette_mask  # noqa: E402


def test_every_anchor_has_palette_colors() -> None:
    for name in ANCHORS:
        assert palette_mask([name]).sum() >= 1


def test_palette_mask_is_narrow_and_hue_correct() -> None:
    mask = palette_mask(["red"])
    assert 1 <= mask.sum() < 40
    for index in np.flatnonzero(mask):
        r, g, b = PALETTE[index]
        assert r > g and r > b  # 赤の範囲は赤成分が最大


def test_union_for_two_tone_and_segment_for_gradient() -> None:
    union = palette_mask(["blue", "purple"])
    assert (union >= palette_mask(["blue"])).all() and (union >= palette_mask(["purple"])).all()
    segment = palette_mask(["blue", "light_blue"], segment=True)
    assert segment.sum() >= palette_mask(["blue"]).sum()


def test_plan_for_user_example_orders_and_restricts() -> None:
    spec = parse_hair_spec(
        "前髪が赤色\n後ろ髪が緑色と黄色の組み合わせ\nツインテールのしっぽ部分は青と紫のツートンカラー"
    )
    plans = plan_hair_layers(spec)
    assert [p.part for p in plans] == ["back_hair", "tail", "bangs"]  # 後ろ -> しっぽ -> 前
    assert plans[1].layer_id == "hair_twintails_tail"
    assert all(p.role == "base_color" and p.allowed.shape == (256,) for p in plans)
    bangs = plans[2]
    assert (bangs.allowed & palette_mask(["blue"])).sum() == 0  # 前髪の許す色に青は無い


def test_colorless_parts_and_overrides() -> None:
    assert plan_hair_layers(parse_hair_spec("ポニーテール")) == []
    plans = plan_hair_layers(parse_hair_spec("red bangs, blue bangs"))
    assert len(plans) == 1 and plans[0].colors == ("blue",)
