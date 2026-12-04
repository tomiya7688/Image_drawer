"""事前学習済みの文章埋め込み(multilingual-e5-small、ONNX)と、複数encoderの連結。"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from image_drawer.training.text_encoder import TextEncoder

E5_DIR_ENV = "IMAGE_DRAWER_E5_DIR"
E5_DEFAULT_DIR = "models/multilingual-e5-small-onnx"
E5_MODEL_FILE = "model_opt2_QInt8.onnx"
E5_MODEL_SHA256 = "4aa4b0cf1f427c3a80cae6d9ce86a2c2ec618c3bd425233752a623331dd1d66d"
E5_TOKENIZER_SHA256 = "2b3f6fc9286922cf30646a1957c81e5655f977d2204c9631b7624f21d6c641b5"
E5_MAX_TOKENS = 128
E5_SOURCE = "https://huggingface.co/nixiesearch/multilingual-e5-small-onnx"
CACHE_LIMIT = 4096
# 参照平均を引く強さ。1だと日英の言語差まで消えて、同じ意味の日英文の類似度が下がる(実測)ため0.5
CENTER_STRENGTH = 0.5

# 埋め込みの平均を引くための中立な参照文。e5の出力は互いに似通う(異方性)ため、
# 色などの小さな差が埋もれないよう、固定の参照文の平均で中心化する(版に含まれる)。
REFERENCE_PROMPTS: tuple[str, ...] = (
    "a girl with long hair standing in a field",
    "a quiet mountain landscape at sunset",
    "白と青が中心の風景の画像",
    "黒い髪の少女が立っている",
    "a city street at night with neon lights",
    "緑の森と小さな家",
    "a cat sleeping on a red sofa",
    "赤い花が咲く庭",
    "a boy holding an umbrella in the rain",
    "海辺の夕焼けと白い船",
    "1girl, solo, blue eyes, school uniform",
    "明るい色の抽象的な模様",
    "a castle on a hill under a cloudy sky",
    "黄色い月と暗い空",
    "a portrait of a woman with a green scarf",
    "雪の積もった山と針葉樹",
)


# {
#   責務: [ _sha256_of: ファイルのSHA-256を返す ]
#   処理: [ 1MiBずつ読んでハッシュへ足す ]
#   引数: [ path: 対象ファイル ]
#   戻り値: [ digest: 16進文字列 ]
# }
def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# {
#   責務: [
#     E5OnnxTextEncoder: multilingual-e5-small(ONNX INT8)の平均プール出力を、参照文の平均で
#     中心化してL2正規化する。日本語・英語・タグ形式を同じ空間へ写す。学習パラメータを持たない
#   ]
#   フィールド: [ dim: 384, encoder_version: 版文字列, _cache: 文->ベクトル(上限あり), _mean: 参照文の平均 ]
# }
class E5OnnxTextEncoder:
    encoder_version = "e5-small-onnx-qint8-v1"
    dim = 384

    # {
    #   責務: [ __init__: モデルとtokenizerを検証して読み込み、参照文の平均を計算する ]
    #   処理: [ 1: ファイルの存在とSHA-256を確認 2: ONNXセッションとtokenizerを作る 3: 参照文の平均を求める ]
    #   引数: [ model_dir: モデルのディレクトリ(省略時は環境変数、無ければmodels/配下) ]
    #   戻り値: [ ]
    #   エラー: [ FileNotFoundError: モデルが無い(入手元を案内)、ValueError: SHA-256の不一致 ]
    # }
    def __init__(self, model_dir: str | Path | None = None) -> None:
        directory = Path(model_dir or os.environ.get(E5_DIR_ENV) or E5_DEFAULT_DIR)
        model_path, tokenizer_path = directory / E5_MODEL_FILE, directory / "tokenizer.json"
        for path in (model_path, tokenizer_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path}がありません。{E5_SOURCE}の{E5_MODEL_FILE}とtokenizer.jsonを"
                    f"配置するか、環境変数{E5_DIR_ENV}でディレクトリを指定してください"
                )
        expected = ((model_path, E5_MODEL_SHA256), (tokenizer_path, E5_TOKENIZER_SHA256))
        for path, sha in expected:
            if _sha256_of(path) != sha:
                raise ValueError(f"SHA-256が想定と違います: {path}")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self._session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=E5_MAX_TOKENS)
        self._cache: dict[str, NDArray[np.float32]] = {}
        self._mean = np.mean([self._raw(text) for text in REFERENCE_PROMPTS], axis=0)

    # {
    #   責務: [ _raw: 平均プールしてL2正規化した素の埋め込み(中心化前)を返す ]
    #   処理: [ 1: "query: "を前置してトークン化 2: ONNX推論 3: 注意マスクで平均 4: 正規化 ]
    #   引数: [ text: 空白を畳んだ文章 ]
    #   戻り値: [ vector: 形状(384,)のfloat64 ]
    # }
    def _raw(self, text: str) -> NDArray[np.float64]:
        encoded = self._tokenizer.encode("query: " + text)
        ids = np.array([encoded.ids], dtype=np.int64)
        mask = np.array([encoded.attention_mask], dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        hidden = self._session.run(None, feeds)[0].astype(np.float64)
        pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
        return pooled[0] / float(np.linalg.norm(pooled[0]))

    # {
    #   責務: [ encode: 文章を中心化したL2ノルム1のfloat32ベクトルにする ]
    #   処理: [ 1: 空白を畳む 2: キャッシュを確認 3: 素の埋め込みから参照平均を引いて正規化 ]
    #   引数: [ training_prompt: 学習用の文章 ]
    #   戻り値: [ vector: 形状(384,)のfloat32 ]
    #   エラー: [ ValueError: 空文字・空白のみ ]
    # }
    def encode(self, training_prompt: str) -> NDArray[np.float32]:
        text = " ".join(training_prompt.split())
        if not text:
            raise ValueError("training_promptが空です")
        cached = self._cache.get(text)
        if cached is None:
            centered = self._raw(text) - CENTER_STRENGTH * self._mean
            norm = float(np.linalg.norm(centered))
            if norm == 0.0:  # 参照文の平均と完全に一致する場合の退避
                centered, norm = self._raw(text), 1.0
            cached = (centered / norm).astype(np.float32)
            if len(self._cache) >= CACHE_LIMIT:
                self._cache.clear()
            self._cache[text] = cached
        return cached.copy()


# {
#   責務: [
#     CompositeTextEncoder: 複数のencoderの出力を重み付きで連結してL2正規化する。
#     SDXLが2つのCLIPを併用するのと同様に、互いに補う表現を1つの条件にまとめる
#   ]
#   フィールド: [ parts: (encoder, 重み)の並び, dim: 各dimの合計, encoder_version: 構成を表す版 ]
# }
class CompositeTextEncoder:
    # {
    #   責務: [ __init__: 部品を検証して保持し、次元と版文字列を決める ]
    #   処理: [ 1: 部品と重みを検証 2: dimを合計 3: 構成を版文字列にする ]
    #   引数: [ parts: (encoder, 重み)の並び, name: 構成の名前 ]
    #   戻り値: [ ]
    #   エラー: [ ValueError: 部品が空、重みが正でない ]
    # }
    def __init__(self, parts: Sequence[tuple[TextEncoder, float]], name: str) -> None:
        if not parts or any(weight <= 0 for _encoder, weight in parts):
            raise ValueError("部品は1つ以上で、重みは正にしてください")
        self.parts = list(parts)
        self.dim = sum(encoder.dim for encoder, _weight in self.parts)
        joined = "+".join(f"{encoder.encoder_version}*{weight:g}" for encoder, weight in self.parts)
        self.encoder_version = f"{name}({joined})"

    # {
    #   責務: [ encode: 各部品の出力に重みを掛けて連結し、L2ノルム1にする ]
    #   処理: [ 1: 各部品でencode 2: 重みを掛けて連結 3: 正規化 ]
    #   引数: [ training_prompt: 学習用の文章 ]
    #   戻り値: [ vector: 形状(dim,)のfloat32 ]
    #   エラー: [ ValueError: 空文字・空白のみ(部品が送出) ]
    # }
    def encode(self, training_prompt: str) -> NDArray[np.float32]:
        pieces = [
            encoder.encode(training_prompt).astype(np.float64) * weight
            for encoder, weight in self.parts
        ]
        vector = np.concatenate(pieces)
        return (vector / float(np.linalg.norm(vector))).astype(np.float32)
