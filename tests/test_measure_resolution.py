"""S-0の再生(座標のk倍と太さの規則)の試験。"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")

from image_drawer.teacher import TeacherPainter  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "measure_resolution", Path(__file__).parents[1] / "scripts" / "measure_resolution.py"
)
measure_resolution = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(measure_resolution)


def test_scale_q8_keeps_pixel_centres_and_clips():
    assert measure_resolution.scale_q8(256, 2, 8) == 640  # 画素1の中心は2倍で画素2.5
    assert measure_resolution.scale_q8(0, 4, 8) == 384
    assert measure_resolution.scale_q8(7 * 256, 2, 8) <= 15 * 256


def test_replay_identity_and_proportional_is_closest():
    pixels = np.full((16, 16, 3), 255, dtype=np.uint8)
    pixels[4:12, 4:12] = (200, 30, 30)
    result = TeacherPainter(16).paint(pixels)
    base, rejected = measure_resolution.replay(result.actions, 16, 1, "fixed")
    assert rejected == 0
    assert np.array_equal(base, result.image)
    errors = {}
    for rule in ("fixed", "proportional"):
        large, _ = measure_resolution.replay(result.actions, 16, 4, rule)
        assert large.shape == (64, 64, 3)
        errors[rule] = measure_resolution.shrunk_mae(large, base)
    assert errors["proportional"] < errors["fixed"]


@pytest.mark.parametrize("extra", [["--n", "0"], ["--factors", "1"], ["--factors", "2", "2"], []])
def test_main_rejects_bad_arguments_and_missing_images(tmp_path, extra):
    argv = ["--images", str(tmp_path), "--out", str(tmp_path / "out.json"), *extra]
    with pytest.raises(SystemExit):
        measure_resolution.main(argv)
    assert not (tmp_path / "out.json").exists()
