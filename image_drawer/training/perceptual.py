"""事前学習済みの画像・文章エンコーダ(SigLIP2)で、描いた絵と文章の一致を測る。

目標画像との画素の類似度(輪郭・色・ヒストグラム)は中身を見ない。ここでは文章と絵の一致を、
別の文章(同じバッチの他の画像の文章)との対比で測る。文章を替えると値が変わるため、
文章を使わない方策に報酬の差が出る。重みは `models/siglip2-base/` に置く(Git管理外)。
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

DEFAULT_MODEL_DIR = "models/siglip2-base"
MISMATCH_LOGIT = -6.0  # 対比の相手が無いときの基準(一致する絵は約-4.7、無関係は約-7.5)
THREADS_ENV = (
    "IMAGE_DRAWER_TORCH_THREADS"  # 学習が複数プロセスで並ぶ環境の、スレッドの取り合いを避ける
)
DEFAULT_THREADS = 2
LOGIT_SCALE = 4.0  # tanhの傾き。logit差4で約0.76になる


# {"責務": "学習用プロンプトから英語のタグ列を取り出す", "引数": "prompt: 日本語の構造化プロンプト", "戻り値": "タグ列。無ければプロンプトそのもの", "処理": "先頭の色・構図の文を除き、'区分: タグ'の右辺をつなぐ"}
def prompt_tags(prompt: str) -> str:
    parts = [s.split(": ", 1)[1].strip() for s in prompt.split("。")[1:] if ": " in s]
    text = re.sub(r"\s+", " ", ", ".join(p for p in parts if p))
    return text or prompt


# {"責務": "SigLIP2で絵と文章の一致を、他の文章との対比で採点する", "フィールド": "model_dir: 重みの場所", "副作用": "文章の埋め込みをキャッシュする", "エラー": "重みが無ければFileNotFoundError"}
class SigLIPAlignScorer:
    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        if not (Path(model_dir) / "model.safetensors").is_file():
            raise FileNotFoundError(
                f"{model_dir}にSigLIP2の重みがありません。python scripts/fetch_models.py で取得してください"
            )
        torch.set_num_threads(
            int(os.environ.get(THREADS_ENV, DEFAULT_THREADS))
        )  # 実測: 4スレッドは並走時に約10倍遅い
        self._torch = torch
        self._model = AutoModel.from_pretrained(model_dir).eval()
        self._processor = AutoProcessor.from_pretrained(model_dir)
        self._text_cache: dict[str, NDArray[np.float32]] = {}

    # {"責務": "特徴取得の出力から埋め込みのテンソルを取り出す", "引数": "output: テンソルまたはpooler_outputを持つ出力", "戻り値": "テンソル"}
    @staticmethod
    def _tensor(output):
        return output.pooler_output if hasattr(output, "pooler_output") else output

    # {"責務": "画像の単位埋め込みを返す", "引数": "rgb: (H,W,3)の0〜1のfloat画像", "戻り値": "単位ベクトル"}
    def image_embedding(self, rgb: NDArray[np.float64]) -> NDArray[np.float32]:
        from PIL import Image

        image = Image.fromarray(np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8))
        inputs = self._processor(images=[image], return_tensors="pt")
        with self._torch.no_grad():
            embedding = self._tensor(self._model.get_image_features(**inputs))
        return self._torch.nn.functional.normalize(embedding, dim=-1)[0].numpy()

    # {"責務": "文章の単位埋め込みをキャッシュ付きで返す", "引数": "text: 文章", "戻り値": "単位ベクトル"}
    def text_embedding(self, text: str) -> NDArray[np.float32]:
        if text not in self._text_cache:
            inputs = self._processor(
                text=[text],
                padding="max_length",
                truncation=True,
                max_length=64,
                return_tensors="pt",
            )
            with self._torch.no_grad():
                embedding = self._tensor(self._model.get_text_features(**inputs))
            self._text_cache[text] = self._torch.nn.functional.normalize(embedding, dim=-1)[
                0
            ].numpy()
        return self._text_cache[text]

    # {"責務": "画像と文章のSigLIP logitを返す", "引数": "image: 画像の単位埋め込み, text: 文章の単位埋め込み", "戻り値": "logit"}
    def logit(self, image: NDArray[np.float32], text: NDArray[np.float32]) -> float:
        scale = float(self._model.logit_scale.detach().exp())
        return float(image @ text) * scale + float(self._model.logit_bias.detach())

    # {"責務": "自分の文章との一致を、他の文章との差で表す", "引数": "rgb: 描いた絵, own_prompt: 自分のプロンプト, other_prompts: 他の画像のプロンプト", "戻り値": "-1〜1(大きいほど、自分の文章に合う)"}
    def align(
        self, rgb: NDArray[np.float64], own_prompt: str, other_prompts: Sequence[str]
    ) -> float:
        image = self.image_embedding(rgb)
        own = self.logit(image, self.text_embedding(prompt_tags(own_prompt)))
        if other_prompts:
            others = [self.logit(image, self.text_embedding(prompt_tags(p))) for p in other_prompts]
            gap = own - sum(others) / len(others)
        else:
            gap = own - MISMATCH_LOGIT
        return math.tanh(gap / LOGIT_SCALE)
