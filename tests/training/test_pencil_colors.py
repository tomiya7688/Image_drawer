"""色鉛筆粒度の色定義と、なめらかな採点のテスト。"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from image_drawer.training.pencil_colors import (  # noqa: E402
    ANCHORS,
    color_words,
    nearest_anchor,
    pencil_adherence,
)


def _patch(name: str, n: int = 300, noise: float = 0.02, lightness: float = 0.0):
    rng = np.random.default_rng(0)
    base = np.array(ANCHORS[name]) / 255.0 + lightness
    return np.clip(base + rng.normal(0, noise, (n, 3)), 0, 1)


def test_color_words_collects_in_order_and_dedupes() -> None:
    assert color_words("blue hair, light blue hair") == ["blue", "light_blue"]
    assert color_words("青い髪、水色の瞳") == ["blue", "light_blue"]
    assert color_words("scared") == []
    assert color_words("金髪") == ["gold"]


def test_nearest_anchor_reads_back_anchor_names() -> None:
    for name in ("red", "blue", "green", "pink", "black", "white", "brown"):
        assert nearest_anchor(_patch(name)) == name


def test_adherence_tolerates_shading_but_not_other_hue() -> None:
    blue = _patch("blue")
    assert pencil_adherence(blue, "blue hair") == 1.0
    assert pencil_adherence(blue + 0.08, "blue hair") > 0.8  # 少し明るい塗りも青
    assert pencil_adherence(_patch("red"), "blue hair") < 0.1


def test_two_colors_accept_midpoint() -> None:
    mid = (_patch("blue") + _patch("light_blue")) / 2
    both = "blue hair, light blue hair"
    assert pencil_adherence(mid, both) == 1.0
    assert pencil_adherence(mid, both) >= pencil_adherence(mid, "blue hair")
    assert pencil_adherence(_patch("red"), both) < 0.1


def test_no_color_or_pixels_returns_none() -> None:
    assert pencil_adherence(_patch("blue"), "a quiet room") is None
    assert pencil_adherence(np.zeros((0, 3)), "blue") is None
