"""NumPy版のスタンプ描画が、純Python版と画素単位で一致することを確認する。"""

import random

import pytest

pytest.importorskip("numpy")

from image_drawer.drawing import pixels, raster_v2  # noqa: E402
from image_drawer.drawing.engine import default_catalog  # noqa: E402

W = H = 40


def _stamp(rng):
    return raster_v2.Stamp(
        rng.randrange(0, W * 256),
        rng.randrange(0, H * 256),
        rng.choice([256, 640, 1500, 2600, 4200]),
        rng.choice([1000, 30000, 65535, rng.randrange(1, 65536)]),
        (0, W - 1, 0, H - 1),
    )


@pytest.mark.parametrize("seed", range(6))
def test_stamp_alphas_np_matches_generator(seed):
    rng = random.Random(seed)
    catalog = default_catalog()
    for preset in catalog.presets:
        stamp = _stamp(rng)
        expected = sorted(raster_v2.stamp_alphas(stamp, preset, seed * 7919 + 13))
        xs, ys, a8 = raster_v2.stamp_alphas_np(stamp, preset, seed * 7919 + 13)
        got = sorted(zip(xs.tolist(), ys.tolist(), a8.tolist()))
        assert got == expected, preset.id


@pytest.mark.parametrize("erase", [False, True])
def test_many_matches_per_pixel(erase):
    rng = random.Random(5)
    catalog = default_catalog()
    for preset in catalog.presets:
        a, b = pixels.PixelBuffer(W, H), pixels.PixelBuffer(W, H)
        for buf in (a, b):  # 下地を同じ乱数で塗る
            r = random.Random(1)
            for off in range(0, W * H * 4, 4):
                buf.data[off : off + 4] = bytes(
                    [r.randrange(256), r.randrange(256), r.randrange(256), r.choice([0, 90, 255])]
                )
        stamps = [
            raster_v2.Stamp(
                rng.randrange(0, W * 256),
                rng.randrange(0, H * 256),
                rng.choice([640, 2600]),
                rng.randrange(1, 65536),
                (0, W - 1, 0, H - 1),
            )
            for _ in range(4)
        ]
        if erase:
            raster_v2.paint_stamps(stamps, preset, 3, a.erase_alpha)
            raster_v2.paint_stamps(stamps, preset, 3, b.erase_alpha, b.erase_alpha_many)
        else:
            raster_v2.paint_stamps(
                stamps, preset, 3, lambda x, y, al: a.paint_over(x, y, (10, 200, 90), al)
            )
            raster_v2.paint_stamps(
                stamps,
                preset,
                3,
                None,
                lambda xs, ys, al: b.paint_over_many(xs, ys, (10, 200, 90), al),
            )
        assert a.data == b.data, preset.id
