"""工程ごとの筆の太さの制約(size_stage_mask)のテスト。既定では従来と同じであることも確認する。"""

import numpy as np
import pytest

pytest.importorskip("numpy")

from image_drawer.drawing import default_catalog  # noqa: E402
from image_drawer.training.config import TrainConfig  # noqa: E402
from image_drawer.training.policy import ParametricPolicy, size_mask  # noqa: E402

SIZES = list(default_catalog().size_px)


def test_rough_forbids_thin_and_refine_forbids_thick():
    rough = size_mask("rough", 256)
    refine = size_mask("refine", 256)
    assert not rough[SIZES.index(1)] and rough[SIZES.index(32)]
    assert refine[SIZES.index(1)] and not refine[SIZES.index(100)]
    assert refine[SIZES.index(32)] and not refine[SIZES.index(50)]


def test_unknown_stage_and_tiny_canvas_never_empty():
    assert size_mask("unknown", 256).all()
    for stage in ("rough", "base_color", "sketch", "final_drawing", "shading", "refine"):
        for side in (8, 32, 64, 256, 1024):
            assert size_mask(stage, side).any()


def test_default_config_hash_unchanged_and_flag_serializes():
    base = TrainConfig()
    assert "size_stage_mask" not in base.to_dict()
    on = TrainConfig(size_stage_mask=True)
    assert on.to_dict()["size_stage_mask"] is True
    assert TrainConfig.from_dict(on.to_dict()).size_stage_mask is True
    assert base.config_hash() != on.config_hash()


def test_policy_mask_only_when_enabled():
    off = ParametricPolicy(TrainConfig(canvas_side=256), 8, np.random.default_rng(0))
    on = ParametricPolicy(
        TrainConfig(canvas_side=256, size_stage_mask=True), 8, np.random.default_rng(0)
    )
    assert off._size_mask("rough") is None
    assert on._size_mask("rough") is not None
