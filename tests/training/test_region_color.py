"""領域の色を決める判定(色相ベース・特徴・重ね合わせ)のテスト。"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from image_drawer.training.region_color import (  # noqa: E402
    FEATURE_DIM,
    RegionColorEnsemble,
    hue_name,
    region_features,
    srgb_to_lab,
)


def _patch(rgb: tuple[float, float, float], n: int = 400, noise: float = 0.03, seed: int = 0):
    rng = np.random.default_rng(seed)
    return np.clip(np.array(rgb) + rng.normal(0, noise, (n, 3)), 0, 1)


def test_srgb_to_lab_known_values() -> None:
    lab = srgb_to_lab(np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]))
    assert lab[0, 0] == pytest.approx(100, abs=0.1) and abs(lab[0, 1]) < 0.1
    assert lab[1, 0] == pytest.approx(0, abs=0.1)


@pytest.mark.parametrize(
    ("rgb", "expected"),
    [
        ((0.85, 0.15, 0.15), "red"),
        ((0.25, 0.4, 0.85), "blue"),
        ((0.95, 0.85, 0.35), "yellow"),
        ((0.95, 0.55, 0.75), "pink"),
        ((0.97, 0.97, 0.97), "white"),
        ((0.1, 0.1, 0.12), "black"),
        ((0.12, 0.14, 0.3), "black"),  # 青みの乗った黒髪
    ],
)
def test_hue_name(rgb: tuple[float, float, float], expected: str) -> None:
    assert hue_name(_patch(rgb)) == expected


def test_features_have_fixed_dimension_and_reject_empty() -> None:
    assert region_features(_patch((0.2, 0.5, 0.8))).shape == (FEATURE_DIM,)
    with pytest.raises(ValueError):
        region_features(np.zeros((0, 3)))


def test_ensemble_learns_and_roundtrips() -> None:
    colors = {"red": (0.85, 0.15, 0.15), "blue": (0.25, 0.4, 0.85), "yellow": (0.95, 0.85, 0.35)}
    xs, ys = [], []
    for seed in range(20):
        for name, rgb in colors.items():
            xs.append(region_features(_patch(rgb, n=300, noise=0.08, seed=seed)))
            ys.append(name)
    model = RegionColorEnsemble.fit(np.array(xs), ys)
    test = np.array(
        [region_features(_patch(rgb, n=300, noise=0.08, seed=99)) for rgb in colors.values()]
    )
    assert model.predict(test) == list(colors)
    restored = RegionColorEnsemble.from_json(model.to_json())
    assert restored.predict(test) == list(colors)
    with pytest.raises(ValueError):
        RegionColorEnsemble.fit(np.zeros((0, FEATURE_DIM)), [])
