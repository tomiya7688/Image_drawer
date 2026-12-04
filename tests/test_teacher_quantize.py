"""教師の筆を行動符号で表せる形へ量子化する処理を固定する。"""

from __future__ import annotations

import math

from image_drawer.teacher.quantize import quantize_stroke, resample
from image_drawer.training.stroke_geometry import DIRECTIONS, StrokeShape, displacement

SIDE = 128


# {"責務": "量子化後の点列が、始点のマスから(方向,長さ段階)の移動だけで届く点であることを確かめる", "引数": "path: 画素座標の点列, shape: 符号の構成", "戻り値": "表せるならTrue"}
def _representable(path, shape: StrokeShape) -> bool:
    cell = (SIDE - 1) / shape.grid
    to_grid = lambda p: (round(p[0] / cell - 0.5), round(p[1] / cell - 0.5))  # noqa: E731
    moves = {
        displacement(shape, d, i) for d in range(DIRECTIONS) for i in range(len(shape.lengths))
    }
    grid = [to_grid(p) for p in path]
    in_grid = all(0 <= x < shape.grid and 0 <= y < shape.grid for x, y in grid)
    return in_grid and all(
        (b[0] - a[0], b[1] - a[1]) in moves for a, b in zip(grid, grid[1:], strict=False)
    )


# {"責務": "長い線は、各線分が最大長以下になる複数の筆に分かれ、各筆は最大K本の線分で、符号で表せる"}
def test_long_stroke_is_split_into_representable_chunks():
    shape = StrokeShape(grid=32)
    chunks = quantize_stroke([(5.0, 5.0), (120.0, 5.0), (120.0, 120.0), (5.0, 120.0)], SIDE, shape)
    assert len(chunks) >= 2
    assert all(len(c) - 1 <= shape.max_segments and _representable(c, shape) for c in chunks)
    limit = max(shape.lengths) * (SIDE - 1) / shape.grid
    assert all(
        math.dist(a, b) <= limit * 1.5 for c in chunks for a, b in zip(c, c[1:], strict=False)
    )


# {"責務": "点だけの筆(点描)は、1本の線分で表される"}
def test_dab_becomes_one_segment():
    shape = StrokeShape(grid=64)
    (chunk,) = quantize_stroke([(40.0, 40.0)], SIDE, shape)
    assert len(chunk) == 2 and _representable(chunk, shape)


# {"責務": "格子を細かくするほど、量子化の誤差が小さくなる"}
def test_finer_grid_has_smaller_error():
    target = (63.3, 41.7)
    errors = []
    for grid in (16, 32, 64, 128):
        (chunk,) = quantize_stroke(
            [(10.0, 10.0), target],
            SIDE,
            StrokeShape(grid=grid, lengths=(1, 2, 3, 5, 8, 13, 21, 34, 55)),
        )
        errors.append(math.dist(chunk[-1], target))
    assert errors[-1] <= errors[0]


# {"責務": "再分割は、始点と終点を保つ"}
def test_resample_keeps_endpoints():
    points = [(0.0, 0.0), (100.0, 0.0)]
    out = resample(points, 30.0)
    assert out[0] == points[0] and out[-1] == points[-1] and len(out) == 5
