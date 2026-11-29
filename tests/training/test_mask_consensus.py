"""マスクの多数決合成と自信度のテスト。"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from image_drawer.training.mask_consensus import (  # noqa: E402
    blend_with_prior,
    consensus,
    largest_components,
    skin_fraction,
    vote,
)


def _box(top: int, left: int, bottom: int, right: int, size: int = 64):
    mask = np.zeros((size, size), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def test_vote_removes_outlier_candidate() -> None:
    good = _box(10, 10, 40, 40)
    outlier = _box(45, 45, 60, 60)
    merged, support = vote([good, good, outlier])
    assert merged[20, 20] and not merged[50, 50]
    assert support[50, 50] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        vote([])
    with pytest.raises(ValueError):
        vote([good, _box(0, 0, 4, 4, size=32)])


def test_largest_components_drops_small_island() -> None:
    mask = _box(5, 5, 40, 40) | _box(55, 55, 58, 58)
    kept = largest_components(mask)
    assert kept[20, 20] and not kept[56, 56]


def test_skin_fraction() -> None:
    rgb = np.zeros((8, 8, 3))
    rgb[...] = (0.95, 0.75, 0.65)  # 肌色
    assert skin_fraction(rgb, np.ones((8, 8), bool)) > 0.9
    rgb[...] = (0.2, 0.3, 0.9)  # 青い髪
    assert skin_fraction(rgb, np.ones((8, 8), bool)) == 0.0


def test_consensus_scores_good_above_broken() -> None:
    rgb = np.full((64, 64, 3), (0.2, 0.3, 0.9))
    good = _box(8, 8, 40, 40)
    _, q_good = consensus([good, good, _box(9, 8, 40, 41)], rgb)
    empty = np.zeros((64, 64), bool)
    _, q_empty = consensus([empty, empty], rgb)
    scattered = [_box(0, 0, 3, 3), _box(60, 60, 63, 63), _box(0, 60, 3, 63)]
    _, q_bad = consensus(scattered, rgb)
    assert q_good.score > 0.5
    assert q_empty.score == 0.0
    assert q_bad.score < q_good.score


def test_blend_with_prior() -> None:
    prob = np.array([1.0, 0.0, 0.0, 0.0])
    assert blend_with_prior(prob, 1.0).tolist() == prob.tolist()
    assert blend_with_prior(prob, 0.0) == pytest.approx(np.full(4, 0.25))
