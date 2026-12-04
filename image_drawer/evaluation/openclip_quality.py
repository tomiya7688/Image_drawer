"""OpenCLIPによるイラスト品質の相対評価。"""

from __future__ import annotations

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from image_drawer.core import Artifact, Score, ScoreSet

if TYPE_CHECKING:
    from image_drawer.steps.base import StepContext

logger = logging.getLogger(__name__)


# {
#   責務: [
#     resolve_device: 実行デバイスを決める
#   ]
#   処理: [
#     autoはCUDAが使えればcuda、使えなければcpuにする。明示指定はそのまま尊重する
#   ]
#   引数: [
#     torch: torchモジュール
#     requested: auto/cuda/cpuなどの指定
#   ]
#   戻り値: [
#     device: デバイス名
#   ]
# }
def resolve_device(torch, requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


# {
#   責務: [
#     is_oom: メモリ不足の例外かを判定する
#   ]
#   処理: [
#     torchのOOM例外型、または文面にout of memoryを含むRuntimeErrorを真とする
#   ]
#   引数: [
#     torch: torchモジュール
#     error: 発生した例外
#   ]
#   戻り値: [
#     is_oom: メモリ不足ならTrue
#   ]
# }
def is_oom(torch, error: BaseException) -> bool:
    oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if isinstance(oom_type, type) and isinstance(error, oom_type):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


# {
#   責務: [
#     build_fallback_plan: OOM時に順に試す実行設定を作る
#   ]
#   処理: [
#     (device, fp16, バッチ大) を、バッチ半減→バッチ1→CPUの順で並べる。精度は常にfp32(GTX 1080の実測でfp16は利点が無い)。CPUは元のバッチ大
#   ]
#   引数: [
#     device: 最初のデバイス
#     batch_size: 最初のバッチ大
#   ]
#   戻り値: [
#     plan: (device, use_fp16, batch_size) の列
#   ]
# }
def build_fallback_plan(device: str, batch_size: int) -> list[tuple[str, bool, int]]:
    if device != "cuda":
        return [(device, False, batch_size)]
    plan = []
    size = batch_size
    while True:
        plan.append(("cuda", False, size))
        if size == 1:
            break
        size = max(1, size // 2)
    plan.append(("cpu", False, batch_size))
    return plan


# {
#   責務: [
#     LazyImages: 画像を使う分だけ読み込んで前処理する
#   ]
#   フィールド: [
#     paths: 画像ファイルの場所の列
#     preprocess: 白背景に合成したRGB画像をテンソルへ変える関数
#     workers: 同時に読み込む画像数
#   ]
#   処理: [
#     スライスで指定された範囲だけを読む。全画像のテンソルを同時にホストメモリへ置かない
#   ]
# }
class LazyImages:
    # {
    #   責務: [
    #     __init__: 画像の場所と前処理を保持する
    #   ]
    #   処理: [
    #     ここでは画像を読まない
    #   ]
    #   引数: [
    #     paths: 画像ファイルの場所の列
    #     preprocess: 前処理の関数
    #     workers: 同時に読み込む画像数。1以上
    #   ]
    #   戻り値: []
    # }
    def __init__(self, paths, preprocess, workers: int = 4) -> None:
        self.paths = list(paths)
        self.preprocess = preprocess
        self.workers = workers

    def __len__(self) -> int:
        return len(self.paths)

    # {
    #   責務: [
    #     load: 画像1枚を読んで前処理する
    #   ]
    #   処理: [
    #     透過を持つ画像は白背景に合成する。透過の無い画像はRGBへの変換だけにする(結果は同じ)
    #   ]
    #   引数: [
    #     path: 画像ファイルの場所
    #   ]
    #   戻り値: [
    #     tensor: 前処理済み画像(CPU)
    #   ]
    # }
    def load(self, path):
        from PIL import Image

        with Image.open(path) as image:
            if image.has_transparency_data:
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                background.alpha_composite(rgba)
                return self.preprocess(background.convert("RGB"))
            return self.preprocess(image.convert("RGB"))

    # {
    #   責務: [
    #     __getitem__: 指定範囲の画像を読んで前処理する
    #   ]
    #   処理: [
    #     複数のスレッドで読み込み、順序は保つ。読み込みが推論より遅く、GPUが待つため
    #   ]
    #   引数: [
    #     window: 読み込む範囲のslice
    #   ]
    #   戻り値: [
    #     tensors: 前処理済み画像(CPU)の列
    #   ]
    # }
    def __getitem__(self, window: slice) -> list:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(self.load, self.paths[window]))


# {
#   責務: [
#     OpenClipQualityEvaluator: 画像と品質を表す文章の類似度を比較する
#   ]
#   フィールド: [
#     weights_path: ローカルのOpenCLIP重み
#     device: auto/cuda/cpuの指定。autoはCUDA可ならGPU、不可ならCPU
#     batch_size: 画像のバッチ推論の大きさ
#   ]
#   処理: [
#     画像と二つの文章のcosine類似度の差を候補ごとに返す。CUDAではfp32で実行し、OOM時はバッチ縮小、CPUの順に戻す
#   ]
# }
class OpenClipQualityEvaluator:
    name = "openclip_quality"
    prompts = ("a high quality illustration", "a low quality illustration")

    # {
    #   責務: [
    #     __init__: オフラインで読み込む重みの場所と実行設定を保持する
    #   ]
    #   処理: [
    #     安全な形式の既存ファイルを指定する
    #   ]
    #   引数: [
    #     weights_path: safetensors形式の重み
    #     device: auto/cuda/cpuなど。既定はauto
    #     batch_size: 1以上の画像バッチ大。既定は16
    #   ]
    #   戻り値: [
    #     なし
    #   ]
    # }
    def __init__(self, weights_path: str, device: str = "auto", batch_size: int = 16) -> None:
        self.weights_path = Path(weights_path)
        if self.weights_path.suffix != ".safetensors" or not self.weights_path.is_file():
            raise ValueError("weights_path must point to an existing .safetensors file")
        if device not in ("auto", "cuda", "cpu"):
            raise ValueError("device must be auto, cuda or cpu")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.device = device
        self.batch_size = batch_size
        with self.weights_path.open("rb") as weights:
            self.version = "ViT-B-32/sha256:" + hashlib.file_digest(weights, "sha256").hexdigest()

    # {
    #   責務: [
    #     _encode: 指定設定で文章と画像を埋め込み、類似度を返す
    #   ]
    #   処理: [
    #     モデルを指定デバイスへ移し、バッチごとにpin_memory/non_blockingで転送して推論する
    #   ]
    #   引数: [
    #     torch: torchモジュール
    #     model: OpenCLIPモデル
    #     tensors: 前処理済み画像(CPU, 3次元)の列
    #     text_tokens: 文章のトークン
    #     setting: (device, use_fp16, バッチ大)。use_fp16は実機の比較検証だけで真にする
    #   ]
    #   戻り値: [
    #     similarities: 候補ごとの(高品質, 低品質)類似度
    #   ]
    #   副作用: [
    #     モデルのデバイスを変更する
    #   ]
    # }
    @staticmethod
    def _encode(torch, model, tensors, text_tokens, setting):
        # 失敗後の再試行でも同じ入力になるよう、移動先と精度は設定だけで決める。
        device, use_fp16, batch_size = setting
        on_cuda = device == "cuda"
        model.to(device)
        results = []
        # autocastはCUDAでfp16を比較するときだけ作る。CPU版のtorchではCUDAの機能に触れない。
        precision = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if on_cuda and use_fp16
            else nullcontext()
        )
        with torch.inference_mode(), precision:
            # 文章の埋め込みは1回だけ作り、長さ1にそろえて全画像で使う。
            text = model.encode_text(text_tokens.to(device))
            text = text / text.norm(dim=-1, keepdim=True)
            # 画像はバッチ単位で転送して推論する。得点の順序は候補の順序のまま。
            for start in range(0, len(tensors), batch_size):
                batch = torch.stack(tensors[start : start + batch_size])
                if on_cuda:
                    batch = batch.pin_memory().to(device, non_blocking=True)
                vector = model.encode_image(batch)
                vector = vector / vector.norm(dim=-1, keepdim=True)
                pairs = (vector.float() @ text.float().T).tolist()
                results.extend((high, low) for high, low in pairs)
        return results

    # {
    #   責務: [
    #     evaluate: 画像候補をOpenCLIPで評価する
    #   ]
    #   処理: [
    #     ローカル画像を読み込み、候補と得点の順序を保つ。OOM時は縮小設定へ順に戻す
    #   ]
    #   引数: [
    #     candidates: ローカル画像を指す候補
    #     context: 実行時の識別子
    #   ]
    #   戻り値: [
    #     score_set: 文章との類似度とその差を含む得点集合
    #   ]
    #   エラー: [
    #     ValueError: 候補が無い、画像が無い、重みが読込中に変わった
    #   ]
    # }
    def evaluate(self, candidates: list[Artifact], context: StepContext) -> ScoreSet:
        if not candidates:
            raise ValueError("OpenCLIP quality evaluation requires at least one candidate")
        for candidate in candidates:
            if not candidate.uri or not Path(candidate.uri).is_file():
                raise ValueError("OpenCLIP quality evaluation requires a local image file")
        import open_clip
        import torch

        # モデル重みは指定されたローカルファイルからだけ読み込む。
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained=str(self.weights_path), device="cpu"
        )
        with self.weights_path.open("rb") as weights:
            loaded_version = "ViT-B-32/sha256:" + hashlib.file_digest(weights, "sha256").hexdigest()
        if loaded_version != self.version:
            raise ValueError("OpenCLIP weights changed while loading")
        model.eval()
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        text_tokens = tokenizer(list(self.prompts))
        # 画像はバッチごとに読み込む。候補が多くてもホストメモリは増え続けない。
        images = LazyImages((candidate.uri for candidate in candidates), preprocess)
        similarities, execution = self._run_with_fallback(torch, model, images, text_tokens)
        scores = []
        for index, (candidate, (high, low)) in enumerate(
            zip(candidates, similarities, strict=True)
        ):
            scores.append(
                Score(
                    id=context.score_id(str(index)),
                    evaluator=self.name,
                    evaluator_version=self.version,
                    components={"high_quality_similarity": high, "low_quality_similarity": low},
                    overall=high - low,
                    metadata={"candidate_artifact_id": candidate.id},
                )
            )
        return ScoreSet(
            id=context.artifact_id(),
            evaluator=self.name,
            evaluator_version=self.version,
            candidate_artifact_ids=[candidate.id for candidate in candidates],
            scores=scores,
            metadata={"prompts": list(self.prompts), "execution": execution},
        )

    # {
    #   責務: [
    #     _run_with_fallback: OOM時にバッチ縮小→CPUの順で再試行する
    #   ]
    #   処理: [
    #     build_fallback_planの設定を順に試す。OOM以外の例外はそのまま送出する。縮小した場合は警告を記録する
    #   ]
    #   引数: [
    #     torch: torchモジュール
    #     model: OpenCLIPモデル
    #     tensors: 前処理済み画像の列(スライスで取り出せるもの)
    #     text_tokens: 文章のトークン
    #   ]
    #   戻り値: [
    #     similarities: 候補ごとの(高品質, 低品質)類似度
    #     execution: 成功した設定と、それまでのOOM回数
    #   ]
    #   エラー: [
    #     RuntimeError: 全設定でOOMになった場合
    #   ]
    # }
    def _run_with_fallback(self, torch, model, tensors, text_tokens):
        device = resolve_device(torch, self.device)
        failures = 0
        message = ""
        for setting in build_fallback_plan(device, self.batch_size):
            try:
                similarities = self._encode(torch, model, tensors, text_tokens, setting)
            except Exception as error:
                if not is_oom(torch, error):
                    raise
                # 例外そのものは保持しない。tracebackが失敗したGPUテンソルを生かし続けるため。
                message = str(error)
            else:
                execution = {
                    "device": setting[0],
                    "fp16": setting[1],
                    "batch_size": setting[2],
                    "oom_failures": failures,
                }
                if failures:
                    logger.warning("OpenCLIP evaluation fell back after OOM: %s", execution)
                return similarities, execution
            # exceptを抜けてtracebackが解放された後で、GPUのキャッシュを返す。
            failures += 1
            if setting[0] == "cuda":
                torch.cuda.empty_cache()
        raise RuntimeError(f"OpenCLIP evaluation ran out of memory in every fallback: {message}")
