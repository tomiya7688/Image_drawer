"""OpenCLIPによるイラスト品質の相対評価。"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from image_drawer.core import Artifact, Score, ScoreSet

if TYPE_CHECKING:
    from image_drawer.steps.base import StepContext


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
#     fallback_plan: OOM時に順に試す実行設定を作る
#   ]
#   処理: [
#     (device, fp16, バッチ大) を、バッチ半減→バッチ1→fp32→CPUの順で並べる。CPUはfp32で元のバッチ大
#   ]
#   引数: [
#     device: 最初のデバイス
#     batch_size: 最初のバッチ大
#   ]
#   戻り値: [
#     plan: (device, use_fp16, batch_size) の列
#   ]
# }
def fallback_plan(device: str, batch_size: int) -> list[tuple[str, bool, int]]:
    if device != "cuda":
        return [(device, False, batch_size)]
    plan = []
    size = batch_size
    while True:
        plan.append(("cuda", True, size))
        if size == 1:
            break
        size = max(1, size // 2)
    plan.append(("cuda", False, 1))
    plan.append(("cpu", False, batch_size))
    return plan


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
#     画像と二つの文章のcosine類似度の差を候補ごとに返す。CUDAではfp16 autocastを使い、OOM時はバッチ縮小、fp32、CPUの順に戻す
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
    #     setting: (device, use_fp16, バッチ大)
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
        device, use_fp16, batch_size = setting
        on_cuda = device == "cuda"
        model.to(device)
        results = []
        with (
            torch.inference_mode(),
            torch.autocast(device_type="cuda", dtype=torch.float16, enabled=on_cuda and use_fp16),
        ):
            text = model.encode_text(text_tokens.to(device))
            text = text / text.norm(dim=-1, keepdim=True)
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
        from PIL import Image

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
        # 画像は透明部分を白背景に合成して前処理し、CPUテンソルにそろえる。
        tensors = []
        for candidate in candidates:
            with Image.open(candidate.uri) as image:
                rgba = image.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                background.alpha_composite(rgba)
                tensors.append(preprocess(background.convert("RGB")))
        similarities = self._run_with_fallback(torch, model, tensors, text_tokens)
        scores = []
        for index, (candidate, (high, low)) in enumerate(zip(candidates, similarities)):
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
            metadata={"prompts": list(self.prompts)},
        )

    # {
    #   責務: [
    #     _run_with_fallback: OOM時にバッチ縮小→fp32→CPUの順で再試行する
    #   ]
    #   処理: [
    #     fallback_planの設定を順に試す。OOM以外の例外はそのまま送出する
    #   ]
    #   引数: [
    #     torch: torchモジュール
    #     model: OpenCLIPモデル
    #     tensors: 前処理済み画像の列
    #     text_tokens: 文章のトークン
    #   ]
    #   戻り値: [
    #     similarities: 候補ごとの(高品質, 低品質)類似度
    #   ]
    #   エラー: [
    #     RuntimeError: 全設定でOOMになった場合
    #   ]
    # }
    def _run_with_fallback(self, torch, model, tensors, text_tokens):
        device = resolve_device(torch, self.device)
        last_error = None
        for setting in fallback_plan(device, self.batch_size):
            try:
                return self._encode(torch, model, tensors, text_tokens, setting)
            except Exception as error:
                if not is_oom(torch, error):
                    raise
                last_error = error
                if setting[0] == "cuda":
                    torch.cuda.empty_cache()
        raise RuntimeError(
            "OpenCLIP evaluation ran out of memory in every fallback"
        ) from last_error
