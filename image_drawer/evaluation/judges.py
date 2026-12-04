"""複数の審査員(破綻・美的品質)を束ね、全員が合格したときだけ合格とする評価の枠組み。

どの審査員も「値が大きいほど良い」に揃える。合否のしきい値は、人が描いた参照画像の
値の分布から決める(下位q分位以上なら合格)。重みはmodels/judges/・models/corrupt/に置く。
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from .corruption import CorruptionDetector

KAWAI_DIR = "models/judges/kawai-convnextv2"
KAWAI_SIDE = 768
KAWAI_WEIGHTS = (1.0, 0.9, 0.5, -0.5, -1.0)  # SS, S, A, B, C(作者の例の重み)


# {"責務": "審査員の共通の形", "フィールド": "name: 識別名, kind: 'corruption'|'aesthetic'など, version: 版", "戻り値(value)": "画像の値。大きいほど良い"}
class Judge(Protocol):
    name: str
    kind: str
    version: str

    def value(self, image: Image.Image) -> float: ...


# {"責務": "破綻分類器を「大きいほど良い」の値(=正常確率)に包む", "フィールド": "detector: CorruptionDetector"}
class CorruptionJudge:
    kind = "corruption"

    def __init__(self, model_dir: str = "models/corrupt/caformer_s36_v0_focal") -> None:
        self.name, self.version = "ai_image_corrupted/caformer_s36", "v0_focal"
        self._detector = CorruptionDetector(model_dir)

    # {"責務": "正常確率を返す", "引数": "image: PIL画像", "戻り値": "0〜1"}
    def value(self, image: Image.Image) -> float:
        return self._detector.score(image).normal


# {"責務": "anime向けConvNeXtV2の美的5段階を加重スカラーにする(作者の嗜好に合わせたモデル)", "補足": "客観的な品質ではなく、2Dイラストの嗜好の審査員として使う"}
class KawaiAestheticJudge:
    kind = "aesthetic"

    def __init__(self, model_dir: str = KAWAI_DIR) -> None:
        import torch
        from transformers import AutoModelForImageClassification

        self.name, self.version = "kawai-aesthetic-scorer-convnextv2", "2025-12"
        self._torch = torch
        self._model = AutoModelForImageClassification.from_pretrained(model_dir).eval()
        self._weights = torch.tensor(KAWAI_WEIGHTS)

    # {"責務": "長辺を768へ拡縮し黒でレターボックスして採点する", "引数": "image: PIL画像", "戻り値": "加重スコア(-1〜1)"}
    def value(self, image: Image.Image) -> float:
        im = image.convert("RGB")
        scale = KAWAI_SIDE / max(im.size)
        im = im.resize(
            (max(1, int(im.width * scale)), max(1, int(im.height * scale))),
            Image.Resampling.LANCZOS,
        )
        canvas = Image.new("RGB", (KAWAI_SIDE, KAWAI_SIDE), (0, 0, 0))
        canvas.paste(im, ((KAWAI_SIDE - im.width) // 2, (KAWAI_SIDE - im.height) // 2))
        arr = (np.asarray(canvas, dtype=np.float32) / 255.0 - [0.485, 0.456, 0.406]) / [
            0.229,
            0.224,
            0.225,
        ]
        tensor = self._torch.from_numpy(arr.transpose(2, 0, 1).astype(np.float32))[None]
        with self._torch.no_grad():
            probs = self._torch.softmax(self._model(pixel_values=tensor).logits, dim=-1)[0]
        return float((probs * self._weights).sum())


# {"責務": "1枚に対する全審査員の結果", "フィールド": "values: 審査員名→値, passed: 審査員名→合否, all_passed: 全員合格か"}
@dataclass(frozen=True)
class Verdict:
    values: dict[str, float]
    passed: dict[str, bool]
    all_passed: bool = field(default=False)


# {"責務": "審査員を束ね、しきい値の較正と全員合格の判定を行う", "フィールド": "judges: 審査員のリスト, thresholds: 名前→しきい値(未較正なら空)"}
class JudgeEnsemble:
    def __init__(self, judges: list[Judge], thresholds: dict[str, float] | None = None) -> None:
        self.judges = judges
        self.thresholds = dict(thresholds or {})

    # {"責務": "全審査員の値を返す", "引数": "image: PIL画像またはバイト列", "戻り値": "名前→値"}
    def values(self, image: Image.Image | bytes) -> dict[str, float]:
        im = Image.open(io.BytesIO(image)) if isinstance(image, (bytes, bytearray)) else image
        return {j.name: j.value(im) for j in self.judges}

    # {"責務": "人が描いた参照画像の値の下位q分位をしきい値にする", "引数": "references: 参照画像, quantile: 下位分位(既定0.05)", "戻り値": "名前→しきい値", "副作用": "self.thresholdsを更新", "エラー": "参照が5枚未満ならValueError"}
    def calibrate(self, references: list[Image.Image], quantile: float = 0.05) -> dict[str, float]:
        if len(references) < 5:
            raise ValueError("較正には参照画像が5枚以上必要です")
        table = [self.values(im) for im in references]
        self.thresholds = {
            j.name: float(np.quantile([row[j.name] for row in table], quantile))
            for j in self.judges
        }
        return dict(self.thresholds)

    # {"責務": "全員が合格したときだけall_passedを真にする", "引数": "image: 画像", "戻り値": "Verdict", "エラー": "未較正ならRuntimeError"}
    def evaluate(self, image: Image.Image | bytes) -> Verdict:
        if not self.thresholds:
            raise RuntimeError("calibrateかload_thresholdsでしきい値を決めてください")
        values = self.values(image)
        passed = {name: values[name] >= self.thresholds[name] for name in values}
        return Verdict(values, passed, all(passed.values()))

    # {"責務": "しきい値を保存する", "引数": "path: JSONの保存先", "副作用": "ファイルを書く"}
    def save_thresholds(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.thresholds, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # {"責務": "保存したしきい値を読む", "引数": "path: JSON"}
    def load_thresholds(self, path: str | Path) -> None:
        self.thresholds = {
            k: float(v) for k, v in json.loads(Path(path).read_text("utf-8")).items()
        }
