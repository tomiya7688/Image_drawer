"""破綻検出器の前処理と、重みがある場合の出力範囲を固定する。"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image_drawer.evaluation import corruption


# {"責務": "指定サイズ・モードのPNGバイト列を作る", "引数": "size: (幅, 高さ), mode: PILのモード, color: 塗り色", "戻り値": "PNGのbytes"}
def _png(size, mode="RGB", color=(200, 30, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, "PNG")
    return buf.getvalue()


# {"責務": "縦長・横長の画像が384×384の正規化テンソルになる"}
@pytest.mark.parametrize("size", [(100, 200), (500, 300), (384, 384)])
def test_preprocess_shape_and_range(size):
    out = corruption.preprocess(_png(size))
    assert out.shape == (1, 3, 384, 384) and out.dtype == np.float32
    assert -3.0 < float(out.min()) and float(out.max()) < 3.0


# {"責務": "透明部分は白背景に合成される"}
def test_preprocess_composites_transparent_on_white():
    transparent = _png((64, 64), "RGBA", (0, 0, 0, 0))
    white = _png((64, 64), "RGB", (255, 255, 255))
    assert np.allclose(corruption.preprocess(transparent), corruption.preprocess(white), atol=1e-5)


# {"責務": "重みが無ければ取得手順つきで失敗する"}
def test_missing_model_reports_fetch_command(tmp_path):
    pytest.importorskip("onnxruntime")
    with pytest.raises(FileNotFoundError, match="fetch_models"):
        corruption.CorruptionDetector(tmp_path)


# {"責務": "重みがある環境では、確率が0〜1で合計1になる"}
def test_score_is_probability_when_model_present():
    pytest.importorskip("onnxruntime")
    if not (Path(corruption.DEFAULT_DIR) / "model.onnx").is_file():
        pytest.skip("models/corruptの重みが未取得")
    score = corruption.CorruptionDetector().score(_png((200, 300)))
    assert 0.0 <= score.corrupted <= 1.0 and abs(score.corrupted + score.normal - 1.0) < 1e-5
