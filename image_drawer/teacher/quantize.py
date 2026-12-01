"""教師の自由な座標の筆を、方策の行動符号(格子の始点＋方向×長さの線分)で表せる形へ量子化する。

符号は design_stroke_action.md のとおり、始点(G×Gの格子)と、最大K本の線分(方向16通り×長さ段階)。
量子化後の折れ線で再描画し、絵がどれだけ劣化するかを測れるようにする。
"""

from __future__ import annotations

import math

from image_drawer.training.stroke_geometry import DIRECTIONS, StrokeShape, displacement

Point = tuple[float, float]


# {"責務": "格子の番号を画素座標へ", "引数": "g: 格子の番号, grid: 格子数, side: キャンバスの一辺", "戻り値": "画素座標(マスの中心)"}
def _to_px(g: float, grid: int, side: int) -> float:
    return (g + 0.5) / grid * (side - 1)


# {"責務": "画素座標を格子の連続座標へ", "引数": "x: 画素座標, grid, side", "戻り値": "格子座標(マスの中心が整数)"}
def _to_grid(x: float, grid: int, side: int) -> float:
    return x / (side - 1) * grid - 0.5


# {"責務": "各線分が最大長以下になるよう、折れ線へ点を足す", "引数": "points: 画素座標の折れ線, max_length: 線分の最大長(px)", "戻り値": "再分割した折れ線"}
def resample(points: list[Point], max_length: float) -> list[Point]:
    out = [points[0]]
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        pieces = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) / max_length))
        out.extend(
            (x0 + (x1 - x0) * i / pieces, y0 + (y1 - y0) * i / pieces) for i in range(1, pieces + 1)
        )
    return out


# {"責務": "1つのまとまり(最大K本の線分)を、符号で表せる折れ線にする", "引数": "chunk: 画素座標の点列, side, shape", "戻り値": "量子化後の画素座標の点列(始点を含む)", "処理": "始点は最寄りのマス。各点は、(方向,長さ段階)の移動で届く点のうち最も近いものを貪欲に選ぶ"}
def quantize_chunk(chunk: list[Point], side: int, shape: StrokeShape) -> list[Point]:
    grid = shape.grid
    clamp = lambda v: min(grid - 1, max(0, round(v)))  # noqa: E731
    gx, gy = _to_grid(chunk[0][0], grid, side), _to_grid(chunk[0][1], grid, side)
    current = (clamp(gx), clamp(gy))
    path = [current]
    targets = [(_to_grid(x, grid, side), _to_grid(y, grid, side)) for x, y in chunk[1:]]
    if not targets:  # 点だけの筆(点描)は、最小の長さの線分で表す
        targets = [(current[0] + 0.01, current[1])]
    for tx, ty in targets:
        best, best_distance = None, math.inf
        for direction in range(DIRECTIONS):
            for index in range(len(shape.lengths)):
                dx, dy = displacement(shape, direction, index)
                end = (current[0] + dx, current[1] + dy)
                if (dx, dy) == (0, 0) or not (0 <= end[0] < grid and 0 <= end[1] < grid):
                    continue
                distance = (end[0] - tx) ** 2 + (end[1] - ty) ** 2
                if distance < best_distance:
                    best, best_distance = end, distance
        if best is None:
            break
        current = best
        path.append(current)
    return [(_to_px(x, grid, side), _to_px(y, grid, side)) for x, y in path]


# {"責務": "筆の折れ線を、符号で表せる複数の筆(各最大K本の線分)に量子化する", "引数": "points: 画素座標の点列, side, shape", "戻り値": "筆(点列)のリスト"}
def quantize_stroke(points: list[Point], side: int, shape: StrokeShape) -> list[list[Point]]:
    max_length = max(shape.lengths) * (side - 1) / shape.grid
    dense = resample(points, max_length) if len(points) > 1 else list(points)
    chunks, start = [], 0
    while start < len(dense) - 1 or (start == 0 and len(dense) == 1):
        chunks.append(dense[start : start + shape.max_segments + 1])
        start += shape.max_segments
        if len(dense) == 1:
            break
    return [quantize_chunk(chunk, side, shape) for chunk in chunks]
