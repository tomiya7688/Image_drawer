"""OpenCLIP評価のGPU fp16・GPU fp32・CPUで、得点の差と推論時間を比べる。"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

from image_drawer.core import Artifact
from image_drawer.evaluation.openclip_quality import LazyImages, OpenClipQualityEvaluator
from image_drawer.steps import StepContext

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
SETTINGS = {"cpu_fp32": ("cpu", False), "cuda_fp32": ("cuda", False), "cuda_fp16": ("cuda", True)}


# 2つの値の大小関係。小さいは-1、同点は0、大きいは1。
def _order(left: float, right: float) -> int:
    return (left > right) - (left < right)


# {
#   責務: [
#     compare_scores: 基準の得点と比べた差と順位の一致を数える
#   ]
#   処理: [
#     得点は高品質の類似度から低品質の類似度を引いた値。差の最大・平均と、全ペアのうち大小関係(小さい・同点・大きい)が同じ割合を返す
#   ]
#   引数: [
#     reference: 基準の得点の列(2件以上)
#     other: 比べる得点の列(同じ順序、同じ件数)
#   ]
#   戻り値: [
#     summary: max_abs_diff、mean_abs_diff、pair_order_agreement
#   ]
#   エラー: [
#     ValueError: 件数が違う、または2件未満
#   ]
# }
def compare_scores(reference: list[float], other: list[float]) -> dict:
    if len(reference) != len(other) or len(reference) < 2:
        raise ValueError("compare_scores requires two score lists of the same length >= 2")
    diffs = [abs(a - b) for a, b in zip(reference, other)]
    pairs = [(i, j) for i in range(len(reference)) for j in range(i + 1, len(reference))]
    same = sum(_order(reference[i], reference[j]) == _order(other[i], other[j]) for i, j in pairs)
    return {
        "max_abs_diff": max(diffs),
        "mean_abs_diff": statistics.fmean(diffs),
        "pair_order_agreement": same / len(pairs),
    }


# {
#   責務: [
#     main: 実画像で3通りの設定を測り、JSONへ書き出す
#   ]
#   処理: [
#     画像を乱数の種で選び、前処理を1スレッドと4スレッドで測り、推論だけの時間を設定ごとに繰り返し測る。最後にevaluateを通しで1回実行する。cpu_fp32を基準にする。画像の名前と中身は出力しない
#   ]
#   引数: [
#     argv: コマンドライン引数。省略時はsys.argv
#   ]
#   戻り値: []
#   副作用: [
#     --outへJSONを書く
#   ]
# }
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.n < 2 or args.batch_size < 1 or args.repeats < 1:
        parser.error("--n must be >= 2, --batch-size and --repeats must be >= 1")

    import open_clip
    import torch

    files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in EXTENSIONS)
    if len(files) < args.n:
        parser.error(f"--images has only {len(files)} images")
    chosen = random.Random(args.seed).sample(files, args.n)

    evaluator = OpenClipQualityEvaluator(args.weights, batch_size=args.batch_size)
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained=args.weights, device="cpu"
    )
    model.eval()
    text_tokens = open_clip.get_tokenizer("ViT-B-32")(list(evaluator.prompts))
    # ファイルキャッシュの差を除くため、一度読んでから、スレッド数ごとに測る。
    LazyImages(chosen, preprocess)[0 : args.n]
    preprocess_seconds = {}
    for workers in (1, 4):
        started = time.perf_counter()
        tensors = LazyImages(chosen, preprocess, workers=workers)[0 : args.n]
        preprocess_seconds[f"workers_{workers}"] = time.perf_counter() - started

    scores: dict[str, list[float]] = {}
    seconds: dict[str, float] = {}
    peak_mib: dict[str, float] = {}
    for name, (device, use_fp16) in SETTINGS.items():
        setting = (device, use_fp16, args.batch_size)
        # 1回目はモデルの転送と初期化を含むため、測定の前に空回しする。
        evaluator._encode(torch, model, tensors[: args.batch_size], text_tokens, setting)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            result = evaluator._encode(torch, model, tensors, text_tokens, setting)
            times.append(time.perf_counter() - started)
        seconds[name] = statistics.median(times)
        scores[name] = [high - low for high, low in result]
        if device == "cuda":
            peak_mib[name] = torch.cuda.max_memory_allocated() / 2**20

    # 利用者が通る経路(読み込み、重みの確認、推論、得点の記録)を通しで確かめる。
    candidates = [
        Artifact(id=f"artifact:verify:{index}", artifact_type="Image", uri=str(path))
        for index, path in enumerate(chosen)
    ]
    context = StepContext("verify", "eval", "openclip_quality", {})
    started = time.perf_counter()
    score_set = evaluator.evaluate(candidates, context)
    end_to_end = {
        "seconds": time.perf_counter() - started,
        "execution": score_set.metadata["execution"],
        "max_abs_diff_from_cuda_fp32": max(
            abs(score.overall - other)
            for score, other in zip(score_set.scores, scores["cuda_fp32"])
        ),
    }

    report = {
        "n": args.n,
        "batch_size": args.batch_size,
        "repeats": args.repeats,
        "seed": args.seed,
        "weights_version": evaluator.version,
        "torch": torch.__version__,
        "open_clip": open_clip.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "preprocess_seconds": preprocess_seconds,
        "end_to_end": end_to_end,
        "inference_seconds": seconds,
        "peak_gpu_mib": peak_mib,
        "score_spread": statistics.pstdev(scores["cpu_fp32"]),
        "versus_cpu_fp32": {
            name: compare_scores(scores["cpu_fp32"], scores[name])
            for name in ("cuda_fp32", "cuda_fp16")
        },
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
