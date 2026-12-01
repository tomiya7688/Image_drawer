"""composite_on_whiteのNumPy版が、純Python版とバイト単位で一致することを確認する。"""

import random

import pytest

pytest.importorskip("numpy")

from image_drawer.drawing import pixels  # noqa: E402


def _buffer(width, height, rng, density):
    buf = pixels.PixelBuffer(width, height)
    for offset in range(0, width * height * 4, 4):
        if rng.random() < density:
            buf.data[offset : offset + 4] = bytes(
                [
                    rng.randrange(256),
                    rng.randrange(256),
                    rng.randrange(256),
                    rng.choice([1, 77, 128, 254, 255, rng.randrange(1, 256)]),
                ]
            )
    return buf


@pytest.mark.parametrize("seed", range(5))
def test_numpy_matches_python(seed):
    rng = random.Random(seed)
    buffers = [_buffer(13, 9, rng, d) for d in (0.9, 0.5, 0.2, 0.0)]
    a = pixels._composite_on_white_numpy(buffers, 13, 9)
    b = pixels._composite_on_white_python(buffers, 13, 9)
    assert a == b
