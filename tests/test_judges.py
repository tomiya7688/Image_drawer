"""審査員の枠組み(較正・全員合格の判定・保存)を、重み無しの疑似審査員で固定する。"""

from __future__ import annotations

import pytest
from PIL import Image

from image_drawer.evaluation.judges import JudgeEnsemble


# {"責務": "画像の赤成分を値として返す疑似審査員", "フィールド": "name: 識別名"}
class RedJudge:
    kind, version = "fake", "t"

    def __init__(self, name: str, scale: float = 1.0) -> None:
        self.name, self._scale = name, scale

    # {"責務": "左上画素の赤を0〜1にして返す", "引数": "image: PIL画像", "戻り値": "値"}
    def value(self, image: Image.Image) -> float:
        return image.convert("RGB").getpixel((0, 0))[0] / 255.0 * self._scale


# {"責務": "指定の赤の単色画像を作る", "引数": "red: 赤成分", "戻り値": "PIL画像"}
def _image(red: int) -> Image.Image:
    return Image.new("RGB", (4, 4), (red, 0, 0))


# {"責務": "較正前の評価は拒否され、参照が少ない較正も拒否される"}
def test_requires_calibration_and_enough_references():
    ensemble = JudgeEnsemble([RedJudge("a")])
    with pytest.raises(RuntimeError):
        ensemble.evaluate(_image(100))
    with pytest.raises(ValueError):
        ensemble.calibrate([_image(100)] * 4)


# {"責務": "下位分位がしきい値になり、全員合格のときだけall_passedが真になる"}
def test_all_judges_must_pass():
    ensemble = JudgeEnsemble([RedJudge("a"), RedJudge("b", scale=0.5)])
    refs = [_image(r) for r in (100, 120, 140, 160, 180, 200, 220, 240, 250, 255)]
    thresholds = ensemble.calibrate(refs, quantile=0.1)
    assert thresholds["a"] == pytest.approx(2 * thresholds["b"])
    assert ensemble.evaluate(_image(200)).all_passed
    low = ensemble.evaluate(_image(10))
    assert not low.all_passed and not any(low.passed.values())


# {"責務": "1人でも不合格ならall_passedは偽になる"}
def test_one_failing_judge_fails_everything():
    ensemble = JudgeEnsemble([RedJudge("a"), RedJudge("b")], {"a": 0.2, "b": 0.9})
    verdict = ensemble.evaluate(_image(128))
    assert verdict.passed == {"a": True, "b": False} and not verdict.all_passed


# {"責務": "しきい値をJSONで保存して読み戻せる"}
def test_threshold_roundtrip(tmp_path):
    ensemble = JudgeEnsemble([RedJudge("a")], {"a": 0.25})
    ensemble.save_thresholds(tmp_path / "t.json")
    other = JudgeEnsemble([RedJudge("a")])
    other.load_thresholds(tmp_path / "t.json")
    assert other.thresholds == {"a": 0.25}
