"""ブラシ描画のnumpy一括版が、元の画素ごとの実装と全画素で一致することを固定する。"""

from __future__ import annotations

import random

import pytest

pytest.importorskip("numpy")

from image_drawer.drawing import pixels, raster_v2
from image_drawer.drawing.catalog import default_catalog


# {"責務": "乱数のスタンプを作る", "引数": "rng: 乱数, side: キャンバス一辺", "戻り値": "Stamp"}
def _random_stamp(rng: random.Random, side: int) -> raster_v2.Stamp:
    diameter_q8 = rng.randrange(256, 256 * 18)
    cx_q8, cy_q8 = rng.randrange(0, side * 256), rng.randrange(0, side * 256)
    extent = diameter_q8 // 2 + raster_v2.AA_HALF_Q12 // 16 + 1
    rect = (
        max(0, (cx_q8 - extent) // 256), min(side - 1, (cx_q8 + extent) // 256 + 1),
        max(0, (cy_q8 - extent) // 256), min(side - 1, (cy_q8 + extent) // 256 + 1),
    )  # fmt: skip
    return raster_v2.Stamp(cx_q8, cy_q8, diameter_q8, rng.choice([65535, 52428, 30000, 9000]), rect)


# {"責務": "全ブラシ・乱数のスタンプで、(x, y, alpha8)の集合が元の列挙と一致する"}
def test_stamp_alpha_arrays_match_python():
    rng = random.Random(3)
    for preset in default_catalog().presets:
        for _ in range(12):
            stamp = _random_stamp(rng, 48)
            seed = rng.randrange(1 << 40)
            expected = sorted(raster_v2.stamp_alphas(stamp, preset, seed))
            xs, ys, alpha = raster_v2.stamp_alpha_arrays(stamp, preset, seed)
            got = sorted(zip(xs.tolist(), ys.tolist(), alpha.tolist(), strict=True))
            assert got == expected, (preset.id, stamp)


# {"責務": "描画と消しゴムの一括適用が、元の1画素ずつの適用と同じ画素列になる"}
def test_batch_paint_and_erase_match_python():
    rng = random.Random(5)
    side = 40
    for preset in default_catalog().presets:
        stamps = [_random_stamp(rng, side) for _ in range(6)]
        seed = rng.randrange(1 << 20)
        fast, slow = pixels.PixelBuffer(side, side), pixels.PixelBuffer(side, side)
        fast.data[:] = slow.data[:] = bytes(rng.randrange(256) for _ in range(side * side * 4))
        if preset.mode == "erase":
            raster_v2.paint_stamps_batch(stamps, preset, seed, fast.erase_alpha_batch)
            raster_v2.paint_stamps(stamps, preset, seed, slow.erase_alpha)
        else:
            rgb = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
            raster_v2.paint_stamps_batch(
                stamps, preset, seed, lambda xs, ys, a: fast.paint_over_batch(xs, ys, rgb, a)
            )
            raster_v2.paint_stamps(
                stamps, preset, seed, lambda x, y, a: slow.paint_over(x, y, rgb, a)
            )
        assert bytes(fast.data) == bytes(slow.data), preset.id
