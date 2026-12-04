"""composite_on_whiteのnumpy経路が純Python経路とビット単位で一致することを固定する。"""

from __future__ import annotations

import random

import pytest

from image_drawer.drawing import pixels

pytest.importorskip("numpy")


# {"責務": "半透明を含む乱数のレイヤーを作る", "引数": "rng: 乱数, side: 一辺", "戻り値": "PixelBuffer"}
def _random_layer(rng: random.Random, side: int) -> pixels.PixelBuffer:
    buffer = pixels.PixelBuffer(side, side)
    for index in range(side * side):
        if rng.random() < 0.5:
            alpha = rng.choice([1, 37, 128, 254, 255, rng.randrange(1, 256)])
            rgb = bytes(rng.randrange(256) for _ in range(3))
            buffer.data[index * 4 : index * 4 + 4] = rgb + bytes([alpha])
    return buffer


# {"責務": "numpy経路と純Python経路の出力が全画素で一致する"}
def test_numpy_composite_matches_python_composite():
    rng = random.Random(7)
    for _ in range(40):
        layers = [_random_layer(rng, 16) for _ in range(rng.randint(1, 5))]
        assert pixels._composite_on_white_numpy(layers, 16, 16) == (
            pixels._composite_on_white_python(layers, 16, 16)
        )
