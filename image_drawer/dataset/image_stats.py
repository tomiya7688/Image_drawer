"""モデルを使わず、画素の統計から構図・明暗・彩度・主体の位置を表す短い語を作る。"""

from __future__ import annotations

from typing import Any

GRID = 16
BRIGHT_AT, DARK_AT = 0.6, 0.3
SIDE_GAP = 0.15  # 上下・左右の明るさの差がこれ以上なら明るい側を述べる
SATURATED_AT, PALE_AT = 0.55, 0.15
HIGH_CONTRAST_AT, FLAT_AT = 0.25, 0.06
DETAIL_AT = 0.12
SUBJECT_MIN_WEIGHT = 0.05  # 主体の重みの合計がこれ未満なら一様な画像とみなす
CENTER_BAND = (0.35, 0.65)


# {
#   責務: [ _cells: 画像をGRID x GRIDへ縮小し、各セルの(明るさ, 彩度)を返す ]
#   処理: [ 1: BOX縮小で画素数を固定 2: 明るさは加重平均、彩度は(最大-最小)/最大 ]
#   引数: [ image: RGBのPillow画像 ]
#   戻り値: [ cells: 行優先のGRID*GRID個の(明るさ0〜1, 彩度0〜1) ]
# }
def _cells(image: Any) -> list[tuple[float, float]]:
    from PIL import Image

    with image.convert("RGB").resize((GRID, GRID), Image.Resampling.BOX) as small:
        data = small.tobytes()
    cells = []
    for i in range(0, len(data), 3):
        red, green, blue = data[i] / 255, data[i + 1] / 255, data[i + 2] / 255
        top, bottom = max(red, green, blue), min(red, green, blue)
        luma = 0.299 * red + 0.587 * green + 0.114 * blue
        cells.append((luma, (top - bottom) / top if top > 0 else 0.0))
    return cells


# {
#   責務: [ _mean: 数列の平均を返す(空なら0) ]
# }
def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


# {
#   責務: [
#     describe_image: 画像の明暗・彩度・コントラスト・構図・主体の位置・細部の多さを、短い日本語の語にする。
#     色名と向きは別の抽出器が扱うため含めない。決定的で、モデルを使わない
#   ]
#   処理: [
#     1: 明るさ(平均が高い・低い) 2: 上下・左右の明るさの差 3: 彩度とコントラスト
#     4: 平均から外れたセルの重心で主体の位置 5: 隣接セルの差で細部の多さ
#   ]
#   引数: [ image: Pillowの画像 ]
#   戻り値: [ phrases: 語の並び。例 ["明るい", "上が明るい", "鮮やか", "中央に主体", "シンプル"] ]
# }
def describe_image(image: Any) -> list[str]:
    cells = _cells(image)
    luma = [cell[0] for cell in cells]
    saturation = _mean([cell[1] for cell in cells])
    mean_luma = _mean(luma)
    phrases = [
        "明るい" if mean_luma >= BRIGHT_AT else "暗い" if mean_luma <= DARK_AT else "中間の明るさ"
    ]
    rows = [luma[r * GRID : (r + 1) * GRID] for r in range(GRID)]
    half = GRID // 2
    top, bottom = (
        _mean([v for row in rows[:half] for v in row]),
        _mean([v for row in rows[half:] for v in row]),
    )
    left, right = (
        _mean([v for row in rows for v in row[:half]]),
        _mean([v for row in rows for v in row[half:]]),
    )
    if abs(top - bottom) >= SIDE_GAP:
        phrases.append("上が明るい" if top > bottom else "下が明るい")
    if abs(left - right) >= SIDE_GAP:
        phrases.append("左が明るい" if left > right else "右が明るい")
    if saturation >= SATURATED_AT:
        phrases.append("鮮やか")
    elif saturation <= PALE_AT:
        phrases.append("淡い色味")
    spread = _mean([(v - mean_luma) ** 2 for v in luma]) ** 0.5
    if spread >= HIGH_CONTRAST_AT:
        phrases.append("コントラストが高い")
    elif spread <= FLAT_AT:
        phrases.append("シンプル")
    phrases += _subject_phrases(luma)
    edge = _mean(
        [abs(rows[r][c] - rows[r][c + 1]) for r in range(GRID) for c in range(GRID - 1)]
        + [abs(rows[r][c] - rows[r + 1][c]) for r in range(GRID - 1) for c in range(GRID)]
    )
    if edge >= DETAIL_AT:
        phrases.append("細部が多い")
    return phrases


# {
#   責務: [ _subject_phrases: 明るさの中央値から外れたセルの重心で、主体のおおよその位置を述べる ]
#   戻り値: [ phrases: 一様な画像は空、中央付近は["中央に主体"]、外れていれば["上寄りに主体"]など ]
# }
def _subject_phrases(luma: list[float]) -> list[str]:
    median = sorted(luma)[len(luma) // 2]
    weights = [abs(v - median) for v in luma]
    total = sum(weights)
    if total / len(weights) < SUBJECT_MIN_WEIGHT:
        return []
    cx = sum(w * (i % GRID + 0.5) for i, w in enumerate(weights)) / total / GRID
    cy = sum(w * (i // GRID + 0.5) for i, w in enumerate(weights)) / total / GRID
    low, high = CENTER_BAND
    if low <= cx <= high and low <= cy <= high:
        return ["中央に主体"]
    dx, dy = cx - 0.5, cy - 0.5
    if abs(dx) >= abs(dy):
        return ["右寄りに主体" if dx > 0 else "左寄りに主体"]
    return ["下寄りに主体" if dy > 0 else "上寄りに主体"]
