"""始点を粗い格子＋マス内の細かい位置の2段階で選ぶ、ストロークの符号を確認する。"""

import random

import numpy as np
import pytest

from image_drawer.training.stroke_geometry import (
    StrokeShape,
    replay_pick,
    start_blocks,
    start_mask,
    walk_stroke,
)


# {"責務": "許可された選択肢から乱数で選ぶpickを作る", "引数": "rng: 乱数, log: 選択の記録", "戻り値": "pick関数", "処理": "マスクが無ければ全体から選ぶ"}
def random_pick(rng: random.Random, log: list):
    def pick(name, mask):
        if mask is None:
            index = rng.randrange(3 if name == "stroke_mode" else 4)
        else:
            allowed = [i for i, ok in enumerate(mask) if ok]
            index = rng.choice(allowed)
        log.append((name, index))
        return index

    return pick


# {"責務": "stroke_grid=128、細かさ4の形状を作る", "戻り値": "StrokeShape"}
def fine_shape():
    return StrokeShape(grid=128, max_segments=4, fine=4)


# {"責務": "細かさの検査: 倍数でなければ拒否し、既定の形状は従来のheadを保つ", "検証": "ValueError・head数・hash互換"}
def test_fine_must_divide_grid_and_default_is_unchanged():
    with pytest.raises(ValueError):
        StrokeShape(grid=32, fine=5)
    assert StrokeShape().head_sizes()["stroke_start"] == 32 * 32
    assert "stroke_start_fine" not in StrokeShape().head_sizes()
    assert StrokeShape(32, 4, fine=1).head_hash() == StrokeShape().head_hash()
    assert StrokeShape(128, 4, fine=4).head_hash() != StrokeShape(128, 4).head_hash()


# {"責務": "2段階の始点のheadは、粗い格子C×Cと細かい位置F×Fになる", "検証": "head数"}
def test_two_stage_start_heads_sizes():
    sizes = fine_shape().head_sizes()
    assert sizes["stroke_start"] == 32 * 32
    assert sizes["stroke_start_fine"] == 4 * 4


# {"責務": "粗いマスの許可は、その中の細かい位置の許可と整合する", "検証": "start_maskの分解と一致"}
def test_start_blocks_agree_with_start_mask():
    shape = fine_shape()
    coarse_mask, fine_masks = start_blocks(shape)
    cells = start_mask(shape).reshape(128, 128)
    for cy in range(32):
        for cx in range(32):
            block = cells[cy * 4 : cy * 4 + 4, cx * 4 : cx * 4 + 4].reshape(-1)
            index = cy * 32 + cx
            assert bool(coarse_mask[index]) == bool(block.any())
            assert np.array_equal(fine_masks[index], block)


# {"責務": "2段階の始点で描いたストロークは、同じ選択から同じ経路に戻せる", "検証": "walkとreplayの経路一致・始点の一致・許可マスの遵守"}
def test_walk_and_replay_round_trip_with_two_stage_start():
    shape = fine_shape()
    rng = random.Random(0)
    for _ in range(50):
        log: list = []
        walked = walk_stroke(shape, None, random_pick(rng, log))
        assert walked.start_cell is not None
        assert walked.path[0] == (walked.start_cell % 128, walked.start_cell // 128)
        names = [name for name, _ in log]
        assert names[1:3] == ["stroke_start", "stroke_start_fine"]
        start_cell = walked.start_cell
        again = walk_stroke(
            shape,
            None,
            replay_pick(walked.mode, start_cell, walked.requested, walked.dirs, walked.lens, shape),
        )
        assert again.path == walked.path
        assert again.dirs == walked.dirs and again.lens == walked.lens


# {"責務": "細かい位置の選択は、選んだ粗いマスの中だけに限られる", "検証": "fine選択の許可マスとの一致"}
def test_fine_choice_stays_inside_chosen_coarse_cell():
    shape = fine_shape()
    rng = random.Random(1)
    for _ in range(30):
        log: list = []
        walked = walk_stroke(shape, None, random_pick(rng, log))
        first = [index for name, index in log if name == "stroke_start"][0]
        cy, cx = divmod(first, 32)
        gx, gy = walked.path[0]
        assert gx // 4 == cx and gy // 4 == cy
