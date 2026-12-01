"""教師描画器(試作v0)が、工程の契約を守り、決定的で、白紙より見本に近い絵を描くことを固定する。"""

from __future__ import annotations

import numpy as np

from image_drawer.teacher import TeacherPainter
from image_drawer.teacher.painter import STAGES, nearest_palette, size_level


# {"責務": "左右で色が違い、中央に暗い図形がある合成画像を作る", "戻り値": "(64,64,3)のuint8"}
def _target() -> np.ndarray:
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, :32] = (230, 200, 120)
    image[:, 32:] = (90, 140, 220)
    image[20:44, 20:44] = (40, 40, 40)
    return image


# {"責務": "全工程が描かれ、拒否が無く、同じ入力から同じActionと画像になる"}
def test_teacher_is_deterministic_and_respects_stage_contract():
    first = TeacherPainter(64, refine_per_px=3.0).paint(_target())
    second = TeacherPainter(64, refine_per_px=3.0).paint(_target())
    assert [r.stage for r in first.reports] == list(STAGES)
    assert all(r.strokes >= 1 for r in first.reports)
    assert first.rejected == 0
    assert [[a.type, a.payload] for a in first.actions] == [
        [a.type, a.payload] for a in second.actions
    ]
    assert np.array_equal(first.image, second.image)


# {"責務": "完成画像が、白紙より見本に近い"}
def test_teacher_final_image_is_closer_than_blank():
    target = _target()
    result = TeacherPainter(64, refine_per_px=3.0).paint(target)
    blank = np.abs(255.0 - target.astype(np.float64)).mean() / 255.0
    assert result.reports[-1].mae < 0.5 * blank


# {"責務": "固定パレットの最近傍と、サイズ段階の選択が正しい"}
def test_palette_and_size_helpers():
    assert int(nearest_palette(np.array([0, 0, 0]))[0]) == 0
    assert int(nearest_palette(np.array([249, 249, 249]))[0]) == 255
    assert size_level(10) == 7 and size_level(1) == 0 and size_level(300) == 18
