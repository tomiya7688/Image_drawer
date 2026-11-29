"""アプリ内で動くONNX Tagger(PixAI v0.9、WD v3系)。外部のサーバーや別のvenvを使わない。

モデルの重みはリポジトリへ含めず、`models/taggers/<family>/` に置く(Git管理外)。
置き場所は環境変数 `IMAGE_DRAWER_TAGGER_DIR`(その下の `<family>/`)か、設定の `model_dir` で変えられる。
ネットワークからは何も取得しない。重みが無ければ「unavailable」として次のTaggerへ進む。
onnxruntime・Pillow・numpyが必要(`pip install image-drawer[tagger]`)。
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .core import PromptExtractionError

TAGGER_DIR_ENV = "IMAGE_DRAWER_TAGGER_DIR"
DEFAULT_TAGGER_DIR = "models/taggers"
FAMILIES = ("pixai-v0.9", "wd-vit-large-v3")
_CATEGORY_NAMES = {0: "general", 4: "character", 9: "rating"}  # 両モデルのselected_tags.csv共通
_SESSIONS: dict[str, _LoadedModel] = {}
_SESSIONS_LOCK = threading.Lock()


@dataclass
class _LoadedModel:
    session: Any
    input_name: str
    side: int
    nchw: bool
    tags: list[tuple[str, int]]
    output_name: str
    lock: threading.Lock


# {
#   責務: [ model_dir_for: familyのモデルを置くディレクトリを決める ]
#   引数: [ family: FAMILIESのどれか、model_dir: 設定で明示したディレクトリ(空なら既定) ]
#   戻り値: [ path: ディレクトリ(存在確認はしない) ]
# }
def model_dir_for(family: str, model_dir: str = "") -> Path:
    if model_dir:
        return Path(model_dir)
    return Path(os.environ.get(TAGGER_DIR_ENV, DEFAULT_TAGGER_DIR)) / family


# {
#   責務: [ _load: model.onnxとselected_tags.csvを読み、セッションを作る(同じ場所は使い回す) ]
#   エラー: [ PromptExtractionError: 重み・依存ライブラリが無い(kind=unavailable) ]
# }
def _load(family: str, directory: Path, device: str = "auto") -> _LoadedModel:
    key = f"{family}|{directory.resolve()}|{device}"
    with _SESSIONS_LOCK:
        if key in _SESSIONS:
            return _SESSIONS[key]
        model_file, tag_file = directory / "model.onnx", directory / "selected_tags.csv"
        if not model_file.is_file() or not tag_file.is_file():
            raise PromptExtractionError(
                "unavailable", f"{family}のモデルがありません: {directory}(取得は行いません)"
            )
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise PromptExtractionError(
                "unavailable", "onnxruntimeがありません(pip install image-drawer[tagger])"
            ) from error
        available = ort.get_available_providers()
        providers = ["CPUExecutionProvider"]
        if device == "auto":
            # CUDA(新しいNVIDIA GPU)→DirectML(DX12のGPU全般。GTX 10系などCUDA 13非対応でも動く)の順
            gpu = [n for n in ("CUDAExecutionProvider", "DmlExecutionProvider") if n in available]
            providers = [*gpu, "CPUExecutionProvider"]
        options = ort.SessionOptions()
        if "DmlExecutionProvider" in providers:  # DirectMLの必須設定
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            # 既定(ALL)の最適化は一部モデルでDirectMLの初期化に失敗し、後続の実行が落ちる
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        session = ort.InferenceSession(str(model_file), options, providers=providers)
        first = session.get_inputs()[0]
        shape = list(first.shape)
        nchw = family.startswith("pixai")
        side = int(shape[2] if nchw else shape[1])
        with tag_file.open(encoding="utf-8", newline="") as handle:
            tags = [(row["name"], int(row["category"])) for row in csv.DictReader(handle)]
        output_name = (
            "prediction"
            if any(o.name == "prediction" for o in session.get_outputs())
            else session.get_outputs()[0].name
        )
        loaded = _LoadedModel(session, first.name, side, nchw, tags, output_name, threading.Lock())
        _SESSIONS[key] = loaded
        return loaded


# {
#   責務: [ _prepare: 画像を白背景のRGBにし、モデルの入力形式(PixAI: NCHW正規化、WD: NHWC BGR 0〜255)にする ]
#   エラー: [ PromptExtractionError: 画像が読めない(kind=invalid_input) ]
# }
def _prepare(model: _LoadedModel, data: bytes) -> Any:
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    try:
        rgba = Image.open(io.BytesIO(data)).convert("RGBA")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise PromptExtractionError("invalid_input", "Taggerへ送る画像が読めない") from error
    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    canvas.alpha_composite(rgba)
    rgb = canvas.convert("RGB")
    if model.nchw:
        resized = rgb.resize((model.side, model.side), Image.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
        array = (array - 0.5) / 0.5
        return np.ascontiguousarray(
            np.expand_dims(array.transpose(2, 0, 1), 0)
        )  # DirectMLは非連続を嫌う
    side = max(rgb.size)
    square = Image.new("RGB", (side, side), (255, 255, 255))
    square.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
    square = square.resize((model.side, model.side), Image.BICUBIC)
    bgr = np.asarray(square, dtype=np.float32)[:, :, ::-1]
    return np.ascontiguousarray(np.expand_dims(bgr, 0))  # DirectMLは非連続を嫌う


@dataclass(frozen=True)
class LocalOnnxTagProvider:
    """アプリ内で動くTagger。PixAI互換のJSON(tags.general/character/rating)を返す。"""

    provider_id: str
    model_id: str
    family: str
    model_dir: str = ""
    threshold: float = 0.35
    character_threshold: float = 0.85
    backend: str = "local_onnx"
    device: str = "auto"  # "auto"はCUDA→DirectMLの順にGPUを使い、無ければCPU。"cpu"は常にCPU

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ValueError(f"familyは{FAMILIES}のどれか: {self.family}")
        if not self.provider_id or not self.model_id:
            raise ValueError("TaggerのID・モデルを指定する")
        if self.device not in {"auto", "cpu"}:
            raise ValueError('deviceは"auto"か"cpu"')
        for value in (self.threshold, self.character_threshold):
            if type(value) not in {int, float} or not 0 <= value <= 1:
                raise ValueError("Tagger閾値は0〜1")

    @property
    def config_fingerprint(self) -> str:
        directory = model_dir_for(self.family, self.model_dir)
        model_file = directory / "model.onnx"
        size = model_file.stat().st_size if model_file.is_file() else 0
        payload = {
            "family": self.family,
            "model_id": self.model_id,
            "size": size,  # 重みが差し替わったら鍵が変わるよう、サイズを含める
            "threshold": self.threshold,
            "character_threshold": self.character_threshold,
            "backend": self.backend,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    # {
    #   責務: [ tag: 画像のタグを、カテゴリ別の閾値以上で返す。ratingは最大の1つだけ ]
    #   引数: [ image: 画像のバイト列、mime_type: 画像の種類 ]
    #   戻り値: [ payload: {"caption", "model", "tags": {"general", "character", "rating"}} ]
    #   エラー: [ PromptExtractionError: 画像不正(invalid_input)・重みや依存が無い(unavailable) ]
    # }
    def tag(self, image: bytes, mime_type: str) -> object:
        if not image or mime_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise PromptExtractionError("invalid_input", "Taggerへ送る画像が不正")
        model = _load(self.family, model_dir_for(self.family, self.model_dir), self.device)
        array = _prepare(model, image)
        with model.lock:
            scores = model.session.run([model.output_name], {model.input_name: array})[0][0]
        groups: dict[str, dict[str, float]] = {"general": {}, "character": {}, "rating": {}}
        for (name, category), score in zip(model.tags, scores, strict=False):
            kind = _CATEGORY_NAMES.get(category)
            if kind == "general" and score >= self.threshold:
                groups["general"][name] = float(score)
            elif kind == "character" and score >= self.character_threshold:
                groups["character"][name] = float(score)
            elif kind == "rating":
                groups["rating"][name] = float(score)
        if groups["rating"]:
            top = max(groups["rating"], key=lambda key: groups["rating"][key])
            groups["rating"] = {top: groups["rating"][top]}
        merged = {**groups["character"], **groups["general"]}
        ordered = sorted(merged, key=lambda name: -merged[name])
        return {"caption": ", ".join(ordered), "model": self.model_id, "tags": groups}
