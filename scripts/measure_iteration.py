"""S-1の基準測定: 学習1反復の時間と内訳、スタンプ合成のnumpyとGPUバッチの比較。

  python scripts/measure_iteration.py --output reports/s1/baseline.json

合成画像と初期方策を使い、カリキュラムを切って全6工程と完成の反復を測る。画質は測らない。
内訳は関数を包んで数える別の周回で取り、合格判定の基準は包まない周回の中央値にする。
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # このcheckoutのimage_drawerを使う


# {
#   責務: [ PhaseClock: 区分ごとの自分だけの経過時間(内側の区分を除く)と回数を数える ]
#   フィールド: [ seconds: 区分ごとの秒, counts: 件数, stack: 計測中の区分, sealed: 内側を分けない区分の深さ ]
# }
class PhaseClock:
    def __init__(self) -> None:
        self.seconds: Counter[str] = Counter()
        self.counts: Counter[str] = Counter()
        self.stack: list[float] = []
        self.sealed = 0

    # {
    #   責務: [ wrap: 関数を包み、呼び出しの時間を指定の区分へ足す ]
    #   処理: [ 封をした区分の内側では分けずに素通しする。内側の区分の時間は外側から引く ]
    #   引数: [ phase: 区分名, function: 対象, seal: 内側を分けないならTrue, on_call: 引数から件数を数える関数 ]
    #   戻り値: [ wrapped: 同じ引数と戻り値の関数 ]
    # }
    def wrap(self, phase, function, seal=False, on_call=None):
        def wrapped(*args, **kwargs):
            if self.sealed:
                return function(*args, **kwargs)
            if on_call is not None:
                on_call(self.counts, args)
            self.counts[phase + "_calls"] += 1
            self.stack.append(0.0)
            self.sealed += int(seal)
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                self.sealed -= int(seal)
                inner = self.stack.pop()
                self.seconds[phase] += elapsed - inner
                if self.stack:
                    self.stack[-1] += elapsed

        return wrapped


# {
#   責務: [ instrumented: 学習の主な関数を一時的にPhaseClockで包む ]
#   処理: [ 再生検査は内側を分けない(基準エンジンで残る仕事のため)。終了時に元へ戻す ]
#   引数: [ clock: 集計先 ]
#   戻り値: [ context: with文で使う ]
# }
@contextmanager
def instrumented(clock: PhaseClock):
    from image_drawer.drawing import Engine, raster_v2
    from image_drawer.drawing import engine as engine_module
    from image_drawer.drawing.stage import StageController
    from image_drawer.training import trainer
    from image_drawer.training.observation import ObservationBuilder
    from image_drawer.training.policy import ParametricPolicy
    from image_drawer.training.reward import RewardEvaluator

    def count_stamps(counts, args):
        counts["stamps"] += len(args[0])

    targets = [
        (raster_v2, "paint_stamps", "paint", False, count_stamps),
        (raster_v2, "plan_stamps", "plan", False, None),
        (Engine, "render", "composite", False, None),
        (engine_module, "composite_on_white", "composed", False, None),
        (StageController, "propose", "controller", False, None),
        (ObservationBuilder, "build", "observation", False, None),
        (ParametricPolicy, "act", "act", False, None),
        (RewardEvaluator, "evaluate_trial", "reward", False, None),
        (trainer, "verify_trial_replay", "replay_check", True, None),
        (trainer.Trainer, "update_policy", "update", False, None),
    ]
    originals = [(owner, name, getattr(owner, name)) for owner, name, *_ in targets]
    try:
        for owner, name, phase, seal, on_call in targets:
            setattr(owner, name, clock.wrap(phase, getattr(owner, name), seal, on_call))
        yield clock
    finally:
        for owner, name, original in originals:
            setattr(owner, name, original)


# {
#   責務: [ require_clean_rollout: 異常終了した試行を含む周回を、基準時間として扱わない ]
#   引数: [ rollout: collect_rolloutの結果 ]
#   戻り値: []
#   エラー: [ RuntimeError: policy_error/engine_errorで終わった試行がある ]
# }
def require_clean_rollout(rollout) -> None:
    from image_drawer.training.optimizer import NON_UPDATING_END_REASONS

    errors = sum(trial.end_reason in NON_UPDATING_END_REASONS for trial in rollout.trials)
    if errors:
        raise RuntimeError(
            f"{errors}/{len(rollout.trials)}試行が異常終了したため、時間を採用しません"
        )


# {
#   責務: [ measure_iterations: 同じ初期状態の1反復を繰り返し測り、内訳を1回取る ]
#   処理: [
#     1: 合成画像のdatasetを作る 2: 毎回新しいTrainerで反復0を実行し、同じ仕事量にする
#     3: ウォームアップ1回の後、包まない周回を繰り返して中央値を取る 4: 包んだ周回で内訳と件数を取る
#   ]
#   引数: [ canvas: キャンバス一辺, repeat: 繰り返し回数, workdir: 一時出力先 ]
#   戻り値: [ result: 時間・内訳・件数・設定 ]
# }
def measure_iterations(canvas: int, repeat: int, workdir: Path) -> dict:
    from run_training_experiment import make_dataset

    from image_drawer.dataset import iter_samples
    from image_drawer.training import TrainConfig
    from image_drawer.training.__main__ import _evaluator, _new_policy
    from image_drawer.training.trainer import Trainer, default_text_encoder

    dataset = make_dataset(workdir, 40)
    config = TrainConfig.from_dict(
        {"canvas_side": canvas, "summary_side": 8, "max_actions": 96,
         "curriculum": {"enabled": False}}
    )  # fmt: skip
    pool = list(iter_samples(dataset, "train"))
    targets: dict = {}

    def one_iteration() -> tuple[float, object]:
        encoder = default_text_encoder(config)
        trainer = Trainer(
            config, _new_policy(config, encoder.dim), encoder,
            _evaluator(config, None), workdir / "run",
        )  # fmt: skip
        trainer._targets = targets  # 目標特徴の作成は初回だけにする
        samples = trainer._pick_samples(0, pool)
        started = time.perf_counter()
        rollout = trainer.collect_rollout(0, samples)
        require_clean_rollout(rollout)
        trainer.update_policy(rollout)
        return time.perf_counter() - started, rollout

    one_iteration()  # ウォームアップ(import・cache・CUDA初期化)
    clean = [one_iteration()[0] for _ in range(repeat)]
    clock = PhaseClock()
    with instrumented(clock):
        total, rollout = one_iteration()
    phases = dict(clock.seconds)
    # 実際に合成し直した分も「合成」に含める(件数はcomposedとして別に出す)
    phases["composite"] = phases.get("composite", 0.0) + phases.pop("composed", 0.0)
    phases["other"] = total - sum(phases.values())
    steps = [step for trial in rollout.trials for step in trial.steps]
    renderer = phases.get("paint", 0.0) + phases.get("composite", 0.0)
    return {
        "canvas_side": canvas,
        "batch_images": config.batch_images,
        "seeds_per_image": config.seeds_per_image,
        "max_actions": config.max_actions,
        "curriculum": False,
        "config_hash": config.config_hash(),
        "clean_seconds": clean,
        "clean_median_seconds": statistics.median(clean),
        "instrumented_seconds": total,
        "phase_seconds": phases,
        "phase_share": {name: value / total for name, value in phases.items()},
        "renderer_share": renderer / total,
        "max_speedup_if_renderer_free": total / (total - renderer),
        "counts": {
            "trials": len(rollout.trials),
            "attempts": len(steps),
            "accepted": sum(step.accepted for step in steps),
            "strokes": clock.counts["paint_calls"],
            "stamps": clock.counts["stamps"],
            "renders": clock.counts["composite_calls"],
            "composed": clock.counts["composed_calls"],
        },
        "end_reasons": dict(Counter(trial.end_reason for trial in rollout.trials)),
    }


# {
#   責務: [ _torch_hard_round: B枚のキャンバスへスタンプを1個ずつ、基準と同じ整数式で一括合成する ]
#   処理: [ 全画素の距離をint64で求め、浮動小数の平方根を整数で2回補正し、source-overを適用する(grainなし・丸筆) ]
#   引数: [ torch: module, canvas: (B,H*W,4)のint64, stamps: (B,4)の中心x/y・径・alpha, preset: ブラシ, rgb: 色(3,) ]
#   戻り値: [ canvas: 合成後の同じ形 ]
# }
def _torch_hard_round(torch, canvas, stamps, preset, rgb):
    u16 = 65535
    side = int(canvas.shape[1] ** 0.5)
    axis = torch.arange(side, device=canvas.device, dtype=torch.int64) * 256
    ys, xs = torch.meshgrid(axis, axis, indexing="ij")
    cx, cy, diameter, alpha = (stamps[:, i : i + 1] for i in range(4))
    radius = diameter * 8
    outer = radius + 2048
    inner = torch.minimum(
        radius * preset.hardness_u16 // u16, torch.clamp(radius - 2048, min=0)
    )  # fmt: skip
    dx, dy = xs.reshape(1, -1) - cx, ys.reshape(1, -1) - cy
    squared = (dx * dx + dy * dy) << 8
    root = torch.sqrt(squared.to(torch.float64)).to(torch.int64)
    for _ in range(2):
        root -= (root * root > squared).to(torch.int64)
        root += ((root + 1) * (root + 1) <= squared).to(torch.int64)
    ramp = torch.div((outer - root) * u16, outer - inner, rounding_mode="floor")
    coverage = torch.where(root <= inner, u16, torch.where(root >= outer, 0, ramp))
    alpha16 = (2 * alpha * coverage + u16) // (2 * u16)
    source = (2 * alpha16 * 255 + u16) // (2 * u16)
    dest_alpha = canvas[..., 3]
    denominator = 255 * source + dest_alpha * (255 - source)
    safe = torch.where(denominator == 0, 1, denominator)
    channels = torch.div(
        2 * (rgb * (source * 255)[..., None]
             + canvas[..., :3] * (dest_alpha * (255 - source))[..., None]) + safe[..., None],
        2 * safe[..., None], rounding_mode="floor",
    )  # fmt: skip
    out = torch.cat([channels, ((2 * denominator + 255) // 510)[..., None]], dim=-1)
    out = torch.where((denominator == 0)[..., None], 0, out)
    # alphaが0の画素は基準と同じく変えない。
    return torch.where((source > 0)[..., None], out, canvas)


# {
#   責務: [ measure_stamps: 同じスタンプ列を、numpy版と、GPUのバッチ版で合成して時間と一致を調べる ]
#   処理: [
#     1: 丸筆(grainなし)を選び、乱数のスタンプをバッチごとに作る 2: numpy版で1枚ずつ合成する
#     3: GPUでB枚を同時に合成し、同じ画素になるか比べる
#     4: 両方をウォームアップした後、実行順を交互にして複数回測り、中央値と生の時間を残す
#   ]
#   引数: [ canvas: キャンバス一辺, batches: バッチの大きさの列, steps: 1枚あたりのスタンプ数, samples: 測定回数 ]
#   戻り値: [ result: バッチごとの時間(マイクロ秒/スタンプ)と一致。CUDAが無ければ理由 ]
# }
def measure_stamps(
    canvas: int, batches: tuple[int, ...] = (1, 32, 256), steps: int = 200, samples: int = 3
) -> dict:
    import numpy as np

    from image_drawer.drawing import raster_v2
    from image_drawer.drawing.catalog import default_catalog
    from image_drawer.drawing.pixels import PixelBuffer

    try:
        import torch
    except ImportError:
        return {"skipped": "torch未導入"}
    if not torch.cuda.is_available():
        return {"skipped": "CUDAが使えない"}
    catalog = default_catalog()
    preset = next(
        p
        for p in catalog.presets
        if p.tip not in ("flat", "soft_round") and p.grain_u16 == 0 and p.mode != "erase"
    )
    rgb = (200, 40, 90)
    result: dict = {"preset": preset.id, "canvas_side": canvas, "stamps_per_canvas": steps}
    rng = np.random.default_rng(0)
    for batch in batches:
        values = np.stack(
            [
                rng.integers(0, canvas * 256, (steps, batch)),
                rng.integers(0, canvas * 256, (steps, batch)),
                rng.integers(256, 12 * 256, (steps, batch)),
                rng.integers(2000, 65535, (steps, batch)),
            ],
            axis=-1,
        )
        device = torch.device("cuda")
        color = torch.tensor(rgb, dtype=torch.int64, device=device)
        data = torch.from_numpy(values).to(device)

        def run_numpy(count: int) -> tuple[float, object]:
            buffers = [PixelBuffer(canvas, canvas) for _ in range(batch)]
            started = time.perf_counter()
            for step in range(count):
                for index in range(batch):
                    cx, cy, diameter, alpha = (int(v) for v in values[step, index])
                    rect = raster_v2.stamp_rect(cx, cy, diameter, canvas, canvas)
                    stamp = raster_v2.Stamp(cx, cy, diameter, alpha, rect)
                    xs, ys, alphas = raster_v2.stamp_alphas_np(stamp, preset, 0)
                    if len(xs):
                        buffers[index].paint_over_many(xs, ys, rgb, alphas)
            elapsed = time.perf_counter() - started
            pixels = [np.frombuffer(bytes(b.data), dtype=np.uint8).reshape(-1, 4) for b in buffers]
            return elapsed, np.stack(pixels)

        def run_cuda(count: int) -> tuple[float, object]:
            image = torch.zeros((batch, canvas * canvas, 4), dtype=torch.int64, device=device)
            torch.cuda.synchronize()
            started = time.perf_counter()
            for step in range(count):
                image = _torch_hard_round(torch, image, data[step], preset, color)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            return elapsed, image.cpu().numpy().astype(np.uint8)

        runners = {"numpy": run_numpy, "cuda": run_cuda}
        for run in runners.values():
            run(min(steps, 5))  # ウォームアップ
        records: list[dict] = []
        differing = 0
        for sample in range(samples):
            order = ["numpy", "cuda"] if sample % 2 == 0 else ["cuda", "numpy"]
            measured = {name: runners[name](steps) for name in order}
            differing = max(differing, int((measured["numpy"][1] != measured["cuda"][1]).sum()))
            records.append(
                {"order": order, **{f"{name}_seconds": measured[name][0] for name in order}}
            )
        result[f"batch_{batch}"] = {
            **{
                f"{name}_us_per_stamp": statistics.median(r[f"{name}_seconds"] for r in records)
                / (steps * batch)
                * 1e6
                for name in runners
            },
            "samples": records,
            "differing_bytes": differing,
        }
    result["device"] = torch.cuda.get_device_name(0)
    result["torch"] = torch.__version__
    result["max_memory_mb"] = torch.cuda.max_memory_allocated() / 1e6
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="結果のJSON(Git管理外)")
    parser.add_argument("--canvas", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args(argv)
    import numpy

    parent = Path(args.output).resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as work:
        iteration = measure_iterations(args.canvas, args.repeat, Path(work))
    result = {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "iteration": iteration,
        "stamps": measure_stamps(args.canvas),
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
