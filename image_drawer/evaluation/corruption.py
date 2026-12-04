"""絵の破綻(崩れた手・体・線など)を、公開の分類器で数値にする評価器。

deepghs/ai_image_corrupted(openrail)のONNXを使う。重みは `models/corrupt/<名前>/model.onnx`
に置く(Git管理外、`scripts/fetch_models.py`で取得)。AI生成画像で学習した分類器なので、
ストロークで描いた画像での較正は別に確認する(設計書 design_scale_up.md)。
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_DIR = "models/corrupt/caformer_s36_v0_focal"
INPUT_SIDE = 384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# {"責務": "画像を分類器の入力テンソルへ変換する", "引数": "image: 画像のバイト列またはPIL画像", "戻り値": "形状(1,3,384,384)のfloat32", "処理": "白背景へ合成→短辺を384へ拡縮(bicubic)→中央切り出し→ImageNet正規化", "エラー": "画像として読めない場合はPILの例外"}
def preprocess(image: bytes | Image.Image) -> np.ndarray:
    im = Image.open(io.BytesIO(image)) if isinstance(image, (bytes, bytearray)) else image
    im = im.convert("RGBA")
    white = Image.new("RGBA", im.size, (255, 255, 255, 255))
    im = Image.alpha_composite(white, im).convert("RGB")
    scale = INPUT_SIDE / min(im.size)
    size = (max(INPUT_SIDE, round(im.width * scale)), max(INPUT_SIDE, round(im.height * scale)))
    im = im.resize(size, Image.Resampling.BICUBIC)
    left, top = (im.width - INPUT_SIDE) // 2, (im.height - INPUT_SIDE) // 2
    im = im.crop((left, top, left + INPUT_SIDE, top + INPUT_SIDE))
    array = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return array.transpose(2, 0, 1)[None].astype(np.float32)


# {"責務": "1枚の画像の破綻確率", "フィールド": "corrupted: 破綻している確率(0〜1), normal: 正常な確率"}
@dataclass(frozen=True)
class CorruptionScore:
    corrupted: float
    normal: float


# {"責務": "ONNX分類器で画像の破綻確率を返す", "フィールド": "model_dir: model.onnxのあるディレクトリ", "エラー": "重みが無い場合はFileNotFoundError、onnxruntime未導入ならImportError"}
class CorruptionDetector:
    def __init__(self, model_dir: str | Path = DEFAULT_DIR) -> None:
        import onnxruntime as ort

        path = Path(model_dir) / "model.onnx"
        if not path.is_file():
            raise FileNotFoundError(
                f"{path}がありません。python scripts/fetch_models.py で取得してください"
            )
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    # {"責務": "画像を採点する", "引数": "image: 画像のバイト列またはPIL画像", "戻り値": "CorruptionScore"}
    def score(self, image: bytes | Image.Image) -> CorruptionScore:
        logits = self._session.run(None, {self._input: preprocess(image)})[0][0]
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()
        return CorruptionScore(corrupted=float(probs[0]), normal=float(probs[1]))
