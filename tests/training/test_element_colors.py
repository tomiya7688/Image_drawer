"""promptの要素と色の対応(髪=青、目=赤)と、要素ごとの採点のテスト。"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from image_drawer.training.element_colors import (  # noqa: E402
    element_color_adherence,
    element_colors,
    element_slot_vector,
)

RED, BLUE = (220 / 255, 40 / 255, 40 / 255), (50 / 255, 80 / 255, 220 / 255)


def test_binds_colors_to_the_named_element() -> None:
    assert element_colors("blue hair, red eyes") == {"hair": "blue", "eyes": "red"}
    assert element_colors("red hair, blue eyes") == {"hair": "red", "eyes": "blue"}
    assert element_colors("青い髪と赤い瞳") == {"hair": "blue", "eyes": "red"}
    assert element_colors("髪は赤、瞳は青") == {"hair": "red", "eyes": "blue"}


def test_binds_without_commas_and_handles_compound_words() -> None:
    assert element_colors("blue hair red eyes") == {"hair": "blue", "eyes": "red"}
    assert element_colors("金髪、白い制服") == {"hair": "yellow", "clothes": "white"}
    assert element_colors("light blue hair") == {"hair": "cyan"}
    assert element_colors("blue_hair, (red eyes:1.2)") == {"hair": "blue", "eyes": "red"}


def test_unbound_or_unrelated_prompts_give_nothing() -> None:
    assert element_colors("long hair, smile") == {}
    assert element_colors("関係のない文") == {}
    assert element_colors("scared girl") == {}  # redがscaredに当たらない


def test_swapped_colors_give_different_vectors_unlike_a_bag() -> None:
    a, b = element_slot_vector("blue hair, red eyes"), element_slot_vector("red hair, blue eyes")
    assert a.sum() == b.sum() == 2
    assert not np.array_equal(a, b)


def test_adherence_checks_each_element_region() -> None:
    rgb = np.ones((8, 8, 3))
    rgb[:4] = BLUE  # 上半分
    rgb[4:] = RED  # 下半分
    top, bottom = np.zeros((8, 8), bool), np.zeros((8, 8), bool)
    top[:4], bottom[4:] = True, True
    masks = {"hair": top, "eyes": bottom}
    right = element_color_adherence(rgb, "blue hair, red eyes", masks)
    swapped = element_color_adherence(rgb, "red hair, blue eyes", masks)
    assert right == pytest.approx(1.0)
    assert swapped == pytest.approx(0.0)
    assert element_color_adherence(rgb, "blue hair", {}) == 0.0  # 領域が無ければ採点しない
