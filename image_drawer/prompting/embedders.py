"""意味検索用の埋め込み器(SemanticTagIndexのEmbedder実装)。重い依存は使う時に読み込む。"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


# {
#   責務: [ E5OnnxEmbedder: アプリ内蔵のmultilingual-e5-small(ONNX INT8)で文を埋め込む(CPU) ]
#   フィールド: [ _encoder: E5OnnxTextEncoder ]
# }
class E5OnnxEmbedder:
    name = "e5-small-onnx"

    def __init__(self, model_dir: str | None = None) -> None:
        from image_drawer.training.text_encoder_onnx import E5OnnxTextEncoder

        self._encoder = E5OnnxTextEncoder(model_dir)

    def embed(self, texts: list[str]) -> NDArray[np.float32]:
        rows = [self._encoder._raw(" ".join(t.split()) or " ") for t in texts]  # noqa: SLF001
        return np.asarray(rows, dtype=np.float32)


# {
#   責務: [ HfEmbedder: Hugging Faceの埋め込みモデル(BGE-M3・Qwen3-Embeddingなど)で文を埋め込む(GPUがあれば使う) ]
#   引数: [ model_id: モデルID、pooling: cls か mean か last、prefix: 文の前置、batch: バッチ幅、max_length: 最大トークン ]
#   フィールド: [ _tokenizer, _model, _device ]
# }
class HfEmbedder:
    def __init__(
        self,
        model_id: str,
        pooling: str = "cls",
        prefix: str = "",
        batch: int = 128,
        max_length: int = 48,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.name = model_id
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_id, padding_side="left" if pooling == "last" else "right"
        )
        self._model = AutoModel.from_pretrained(model_id, torch_dtype=dtype).to(self._device).eval()
        self._pooling, self._prefix, self._batch, self._max = pooling, prefix, batch, max_length

    def embed(self, texts: list[str]) -> NDArray[np.float32]:
        import torch

        out: list[NDArray[np.float32]] = []
        for start in range(0, len(texts), self._batch):
            chunk = [self._prefix + t for t in texts[start : start + self._batch]]
            enc = self._tokenizer(
                chunk, padding=True, truncation=True, max_length=self._max, return_tensors="pt"
            ).to(self._device)
            with torch.no_grad():
                hidden = self._model(**enc).last_hidden_state.float()
            if self._pooling == "cls":
                pooled = hidden[:, 0]
            elif self._pooling == "last":
                pooled = hidden[:, -1]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)
