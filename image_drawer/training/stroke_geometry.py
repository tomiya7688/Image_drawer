"""離散ストロークの幾何(格子・方向・長さ・逐次マスク)。numpyだけで、目標画像を知らない。

仕様は docs/developers/design_stroke_action.md 2.1節。
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

DIRECTIONS = 16  # 22.5度刻み
MODE_NEW, MODE_CONTINUE = 0, 1
DEFAULT_LENGTHS: tuple[int, ...] = (1, 2, 3, 5, 8, 13)
GridPoint = tuple[int, int]
# (head名, 選んだ添字, 許可マスク|None)。log確率とエントロピーの対象になる項。
Term = tuple[str, int, "NDArray[np.bool_] | None"]
Pick = Callable[[str, "NDArray[np.bool_] | None"], int]


# {
#   責務: [ StrokeShape: ストローク表現の構成(格子G、最大線分数K、長さ段階)。head構成hashの元 ]
# }
@dataclass(frozen=True)
class StrokeShape:
    grid: int = 32  # 位置の格子(実効)。始点の粗い格子はgrid//fine
    max_segments: int = 4
    lengths: tuple[int, ...] = DEFAULT_LENGTHS
    fine: int = 1  # 始点を粗い格子＋マス内の細かい位置の2段階で選ぶ時の細かさ(F)。1は従来どおり

    # {
    #   責務: [ __post_init__: 構成値を検証する ]
    #   エラー: [ ValueError: 整数でない・1未満・長さ段階が空または重複・正でない ]
    # }
    def __post_init__(self) -> None:
        for name in ("grid", "max_segments"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"stroke_{name}は1以上の整数にしてください: {value!r}")
        lengths = tuple(self.lengths)
        if not lengths or len(set(lengths)) != len(lengths):
            raise ValueError("stroke_lengthsは重複のない1個以上の整数にしてください")
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in lengths):
            raise ValueError(f"stroke_lengthsは1以上の整数にしてください: {lengths!r}")
        object.__setattr__(self, "lengths", lengths)
        if isinstance(self.fine, bool) or not isinstance(self.fine, int) or self.fine < 1:
            raise ValueError(f"stroke_fineは1以上の整数にしてください: {self.fine!r}")
        if self.grid % self.fine:
            raise ValueError(
                f"stroke_gridはstroke_fineの倍数にしてください: {self.grid}/{self.fine}"
            )

    # {
    #   責務: [ coarse: 始点の粗い格子の一辺(C=grid//fine) ]
    # }
    @property
    def coarse(self) -> int:
        return self.grid // self.fine

    # {
    #   責務: [ head_sizes: ストローク用headの出力数(設計書4節)。dir/lenは線分ごとに別head ]
    # }
    def head_sizes(self) -> dict[str, int]:
        if self.fine == 1:  # 従来どおり(headの名前と数を変えない)
            start = {"stroke_start": self.grid * self.grid}
        else:  # 粗い格子(C×C)と、マス内の細かい位置(F×F)の2段階
            start = {
                "stroke_start": self.coarse * self.coarse,
                "stroke_start_fine": self.fine * self.fine,
            }
        sizes = {
            **start,
            "stroke_mode": 2,
            "stroke_segments": self.max_segments,
        }
        for index in range(self.max_segments):
            sizes[f"stroke_dir_{index}"] = DIRECTIONS
            sizes[f"stroke_len_{index}"] = len(self.lengths)
        return sizes

    # {
    #   責務: [ head_hash: head名・出力数・G・K・方向数・長さ段階のSHA-256。checkpointの互換検査に使う ]
    # }
    def head_hash(self) -> str:
        payload = {
            "heads": self.head_sizes(),
            "grid": self.grid,
            "max_segments": self.max_segments,
            "directions": DIRECTIONS,
            "lengths": list(self.lengths),
        }
        if self.fine > 1:  # 従来の形式のhashを保つ
            payload["fine"] = self.fine
        text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


# {
#   責務: [ _round_half_away: 0.5を0から遠い方へ丸める ]
# }
def _round_half_away(value: float) -> int:
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


# {
#   責務: [ displacement_table: 方向x長さの整数変位(格子単位)。形状(16, 長さ段階数, 2)=(dx, dy) ]
#   補足: [ 同じlengthsの結果をキャッシュして使い回す。返す配列は読み取り専用 ]
#   処理: [ θ=d x 22.5度、d=0が+x、yは下向き正の時計回り。変位は(round(L cos θ), round(L sin θ)) ]
# }
@lru_cache(maxsize=64)
def displacement_table(lengths: tuple[int, ...]) -> NDArray[np.int64]:
    table = np.zeros((DIRECTIONS, len(lengths), 2), dtype=np.int64)
    for direction in range(DIRECTIONS):
        theta = direction * 22.5 * math.pi / 180.0
        for index, length in enumerate(lengths):
            table[direction, index] = (
                _round_half_away(length * math.cos(theta)),
                _round_half_away(length * math.sin(theta)),
            )
    table.flags.writeable = False
    return table


# {
#   責務: [ displacement: 方向と長さ段階の添字から整数変位(dx, dy)を返す ]
# }
def displacement(shape: StrokeShape, direction: int, length_index: int) -> GridPoint:
    dx, dy = displacement_table(shape.lengths)[direction, length_index]
    return int(dx), int(dy)


# {
#   責務: [ valid_moves: 位置posから動ける(方向, 長さ段階)の真偽。形状(16, 長さ段階数) ]
#   処理: [ 終点が0<=gx,gy<G(境界上を含む)で、変位が(0,0)でないものだけTrue ]
# }
def valid_moves(shape: StrokeShape, pos: GridPoint) -> NDArray[np.bool_]:
    table = displacement_table(shape.lengths)
    ends_x, ends_y = pos[0] + table[..., 0], pos[1] + table[..., 1]
    inside = (ends_x >= 0) & (ends_x < shape.grid) & (ends_y >= 0) & (ends_y < shape.grid)
    return inside & ((table[..., 0] != 0) | (table[..., 1] != 0))


# {
#   責務: [ start_mask: 1本目の線分を引ける始点マスの真偽(長さG*G、添字はgy*G+gx) ]
#   補足: [ 同じ形状の結果をキャッシュして使い回す。返す配列は読み取り専用 ]
# }
@lru_cache(maxsize=64)
def start_mask(shape: StrokeShape) -> NDArray[np.bool_]:
    table = displacement_table(shape.lengths)
    grid = shape.grid
    axis = np.arange(grid)
    gx, gy = np.meshgrid(axis, axis)  # [gy, gx]
    ends_x = gx[..., None, None] + table[..., 0]
    ends_y = gy[..., None, None] + table[..., 1]
    inside = (ends_x >= 0) & (ends_x < grid) & (ends_y >= 0) & (ends_y < grid)
    moving = (table[..., 0] != 0) | (table[..., 1] != 0)
    mask = (inside & moving).any(axis=(2, 3)).reshape(-1)
    mask.flags.writeable = False
    return mask


# {
#   責務: [ start_blocks: 2段階の始点について、粗いマスの許可と、粗いマスごとの細かい位置の許可を返す ]
#   戻り値: [ (粗いマスの許可 C*C, 細かい位置の許可 (C*C, F*F)) ]
#   処理: [ start_maskを C×F の格子に分け、粗いマスは中に1つでも許可があれば許可。細かい位置は、その粗いマスの中の許可 ]
#   補足: [ fine=1のときは使わない。返す配列は読み取り専用 ]
# }
@lru_cache(maxsize=64)
def start_blocks(shape: StrokeShape) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    fine, coarse = shape.fine, shape.coarse
    cells = start_mask(shape).reshape(coarse, fine, coarse, fine)  # [cy, fy, cx, fx]
    coarse_mask = cells.any(axis=(1, 3)).reshape(-1)
    fine_masks = cells.transpose(0, 2, 1, 3).reshape(coarse * coarse, fine * fine)
    coarse_mask.flags.writeable = False
    fine_masks.flags.writeable = False
    return coarse_mask, fine_masks


# {
#   責務: [ StrokeWalk: 1本のストロークの選択列と、確定した格子点の経路 ]
#   フィールド: [
#     terms: log確率とエントロピーの対象(head名, 添字, マスク)の列
#     mode: 0=new/1=continue, start_cell: newのときだけ始点マス添字
#     requested: segments headで選んだ線分数, dirs/lens: 実際に引いた線分の添字, path: 格子点
#   ]
# }
@dataclass(frozen=True)
class StrokeWalk:
    terms: tuple[Term, ...]
    mode: int
    start_cell: int | None
    requested: int
    dirs: tuple[int, ...]
    lens: tuple[int, ...]
    path: tuple[GridPoint, ...]

    @property
    def segments(self) -> int:
        return len(self.dirs)

    @property
    def truncated(self) -> int:
        return self.requested - len(self.dirs)


# {
#   責務: [ walk_stroke: 選択を逐次に確定し、マスと経路を作る(サンプル・log確率・変換で共通) ]
#   処理: [
#     1: start_mode(continueは直前の終点がある時だけ)
#     2: newならstart、segments
#     3: 線分ごとに、確定済みの現在位置から終点が盤面内の方向、続いてその方向で盤面内の長さだけ許可
#     4: 全候補が無効なら、そこまでの線分で確定する
#   ]
#   引数: [ shape, prev_end: 直前ストロークの終点(なければNone), pick: (head名, マスク)->添字 ]
#   戻り値: [ walk ]
#   エラー: [ ValueError: pickがマスク外・範囲外を返した、線分が0本 ]
# }
def walk_stroke(shape: StrokeShape, prev_end: GridPoint | None, pick: Pick) -> StrokeWalk:
    terms: list[Term] = []

    def take(name: str, mask: NDArray[np.bool_] | None, size: int) -> int:
        index = pick(name, mask)
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise ValueError(f"{name}の選択は整数にしてください: {index!r}")
        index = int(index)
        if not 0 <= index < size or (mask is not None and not mask[index]):
            raise ValueError(f"{name}の選択が許可されていません: {index}")
        terms.append((name, index, mask))
        return index

    cells = start_mask(shape)
    can_continue = prev_end is not None and bool(valid_moves(shape, prev_end).any())
    mode = take("stroke_mode", np.array([bool(cells.any()), can_continue]), 2)
    start_cell: int | None = None
    if mode == MODE_NEW and shape.fine == 1:
        start_cell = take("stroke_start", cells, shape.grid * shape.grid)
        pos = (start_cell % shape.grid, start_cell // shape.grid)
    elif mode == MODE_NEW:
        coarse_mask, fine_masks = start_blocks(shape)
        coarse_index = take("stroke_start", coarse_mask, shape.coarse * shape.coarse)
        fine_index = take("stroke_start_fine", fine_masks[coarse_index], shape.fine * shape.fine)
        cy, cx = divmod(coarse_index, shape.coarse)
        fy, fx = divmod(fine_index, shape.fine)
        pos = (cx * shape.fine + fx, cy * shape.fine + fy)
        start_cell = pos[1] * shape.grid + pos[0]
    else:
        assert prev_end is not None
        pos = prev_end
    requested = take("stroke_segments", None, shape.max_segments) + 1
    table = displacement_table(shape.lengths)
    path = [pos]
    dirs: list[int] = []
    lens: list[int] = []
    previous: int | None = None
    for index in range(requested):
        valid = valid_moves(shape, pos)
        absolute_ok = valid.any(axis=1)
        if previous is None:
            direction_mask = absolute_ok
        else:  # 相対方向: 添字rは絶対方向(previous+r)%16
            direction_mask = absolute_ok[(previous + np.arange(DIRECTIONS)) % DIRECTIONS]
        if not direction_mask.any():
            break
        relative = take(f"stroke_dir_{index}", direction_mask, DIRECTIONS)
        absolute = relative if previous is None else (previous + relative) % DIRECTIONS
        length_index = take(f"stroke_len_{index}", valid[absolute], len(shape.lengths))
        dx, dy = table[absolute, length_index]
        pos = (pos[0] + int(dx), pos[1] + int(dy))
        path.append(pos)
        dirs.append(relative)
        lens.append(length_index)
        previous = absolute
    if not dirs:
        raise ValueError("引ける線分がありません")
    return StrokeWalk(
        tuple(terms), mode, start_cell, requested, tuple(dirs), tuple(lens), tuple(path)
    )


# {
#   責務: [ replay_pick: 記録済みの選択(ActionChoiceの値)を返すpick。log確率の再計算と変換検証に使う ]
# }
def replay_pick(
    mode: int,
    start_cell: int | None,
    requested: int,
    dirs: tuple[int, ...],
    lens: tuple[int, ...],
    shape: StrokeShape | None = None,
) -> Pick:
    def pick(name: str, mask: NDArray[np.bool_] | None) -> int:
        if name == "stroke_mode":
            return mode
        if name in ("stroke_start", "stroke_start_fine"):
            if start_cell is None:
                raise ValueError("stroke_startがありません")
            if shape is None or shape.fine == 1:
                return start_cell
            gx, gy = start_cell % shape.grid, start_cell // shape.grid
            if name == "stroke_start":
                return (gy // shape.fine) * shape.coarse + gx // shape.fine
            return (gy % shape.fine) * shape.fine + gx % shape.fine
        if name == "stroke_segments":
            return requested - 1
        kind, _, text = name.rpartition("_")
        values = dirs if kind == "stroke_dir" else lens
        if int(text) >= len(values):
            raise ValueError(f"{name}の選択がありません(線分数の不一致)")
        return values[int(text)]

    return pick
