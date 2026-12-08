"""学習設定（TrainConfig、CurriculumConfig、RewardConfig）の検証とJSON化。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from image_drawer.training.stroke_geometry import DEFAULT_LENGTHS, StrokeShape

# 固定の7工程。Policyが飛び先を選べない順序（固定工程表）。
STAGE_IDS: tuple[str, ...] = (
    "rough",
    "sketch",
    "final_drawing",
    "base_color",
    "shading",
    "refine",
    "finish",
)

# 学習重みを持てるReward成分名（RewardBreakdown.componentsのキーと一致）。
REWARD_COMPONENTS: tuple[str, ...] = (
    "shape",
    "outline",
    "color",
    "perceptual",
    "text_match",
    "text_attr",
    "text_align",
    "progress",
    "action_cost",
    "final_bonus",
    "failure_penalty",
)

# 記録・評価だけに使い、更新には使わない成分(重み0)。outline/color/perceptualは
# progress(potentialの差)を特徴群で分解した記録で、学習はprogressで行う(二重計上しない)。
_RECORD_ONLY_COMPONENTS = frozenset(
    {"shape", "outline", "color", "perceptual", "text_match", "text_attr", "text_align"}
)


# {
#   責務: [
#     RewardConfig: Reward成分の学習重みと正本の定数を保持する
#   ]
#   フィールド: [
#     reward_profile_id: stage_reward_v2.jsonのreward_profile_id
#     reward_impl_version: 暫定数値化の版
#     training_weights: 成分名から学習重みへの対応。0は記録のみ
#     action_cost_scale: 全attemptに課すコストの係数(0.05/max_actions)
#     final_bonus_scale: final_qualityに掛ける係数
#     failure_penalty: 予算超過などの終了時の加点(負)
#   ]
# }
@dataclass(frozen=True)
class RewardConfig:
    reward_profile_id: str = "image-only-stage-reward-baseline-v2"
    reward_impl_version: str = "stage-reward-impl-v0"
    training_weights: Mapping[str, float] = field(
        default_factory=lambda: {
            name: 0.0 if name in _RECORD_ONLY_COMPONENTS else 1.0 for name in REWARD_COMPONENTS
        }
    )
    action_cost_scale: float = 0.05
    final_bonus_scale: float = 2.0
    failure_penalty: float = -1.0
    semantic_model_dir: str = "models/siglip2-base"  # text_alignの重み>0のときに読むSigLIP2の場所

    # {
    #   責務: [__post_init__: 成分名・重み・係数の範囲を検証する]
    #   処理: [
    #     1: 未知の成分名と欠落を拒否する
    #     2: 重みと係数が有限で、重みが0以上であることを確認する
    #   ]
    #   エラー: [ValueError: 成分名の過不足、非有限値、負の重み]
    # }
    def __post_init__(self) -> None:
        # 未知の成分名を黙って無視すると、重みの付け間違いが学習に効かないままになる。
        names = set(self.training_weights)
        if names != set(REWARD_COMPONENTS):
            raise ValueError(
                f"training_weightsの成分名が不正です: 不足={sorted(set(REWARD_COMPONENTS) - names)}"
                f" 未知={sorted(names - set(REWARD_COMPONENTS))}"
            )
        for name, weight in self.training_weights.items():
            _require_finite(f"training_weights[{name}]", weight)
            if weight < 0:
                raise ValueError(f"training_weights[{name}]は0以上にしてください: {weight}")
        _require_finite("action_cost_scale", self.action_cost_scale)
        _require_finite("final_bonus_scale", self.final_bonus_scale)
        _require_finite("failure_penalty", self.failure_penalty)
        if self.action_cost_scale < 0 or self.final_bonus_scale < 0 or self.failure_penalty > 0:
            raise ValueError("action_cost_scale/final_bonus_scaleは0以上、failure_penaltyは0以下")
        if not self.reward_profile_id or not self.reward_impl_version:
            raise ValueError("reward_profile_idとreward_impl_versionは空にできません")


# {
#   責務: [
#     CurriculumConfig: 工程を増やしながら学習する段階を保持する
#   ]
#   フィールド: [
#     enabled: カリキュラムを使うか
#     stage_counts: 各段階で描く先頭工程の数(1〜6)。最後は全7工程(7)でなければならない
#     iterations_per_stage: 各段階に割り当てるiteration数(stage_countsと同じ長さ)
#   ]
# }
@dataclass(frozen=True)
class CurriculumConfig:
    enabled: bool = False
    stage_counts: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)
    iterations_per_stage: tuple[int, ...] = (10, 10, 10, 10, 10, 10, 140)

    # {
    #   責務: [__post_init__: 段階の長さ・単調増加・最終段階を検証する]
    #   エラー: [ValueError: 長さの不一致、範囲外、非単調、最終段階が全工程でない]
    # }
    def __post_init__(self) -> None:
        if len(self.stage_counts) != len(self.iterations_per_stage) or not self.stage_counts:
            raise ValueError("stage_countsとiterations_per_stageは同じ長さの非空にしてください")
        if any(not 1 <= count <= len(STAGE_IDS) for count in self.stage_counts):
            raise ValueError(f"stage_countsは1〜{len(STAGE_IDS)}にしてください")
        if list(self.stage_counts) != sorted(set(self.stage_counts)):
            raise ValueError("stage_countsは重複なく増加させてください")
        if self.stage_counts[-1] != len(STAGE_IDS):
            raise ValueError("最終段階は全工程で学習してください(完成の主張は全工程のみ)")
        if any(count <= 0 for count in self.iterations_per_stage):
            raise ValueError("iterations_per_stageは正の整数にしてください")

    # {
    #   責務: [stop_after_stage: iterationに対応する打切り工程を返す]
    #   引数: [iteration: 0始まりのiteration番号]
    #   戻り値: [stage_id: 打切り工程。全工程の段階またはカリキュラム無効ならNone]
    # }
    def stop_after_stage(self, iteration: int) -> str | None:
        if not self.enabled:
            return None
        remaining = iteration
        for count, length in zip(self.stage_counts, self.iterations_per_stage):
            if remaining < length:
                return None if count == len(STAGE_IDS) else STAGE_IDS[count - 1]
            remaining -= length
        # 予定を超えたiterationは最終段階(全工程)として扱う。
        return None


# {
#   責務: [
#     TrainConfig: Trainerの全設定を保持し、検証・JSON化・ハッシュ化を担う
#   ]
#   フィールド: [
#     master_seed: SeedSequenceの根
#     text_encoder_id: register_text_encoderで登録したID
#     canvas_side: キャンバス一辺(画素)
#     max_actions: 受理Actionの上限
#     batch_images / seeds_per_image: B・K
#     iterations: 総iteration数
#     その他: 設計書4.2・4.3節の学習ハイパーパラメータ
#   ]
# }
@dataclass(frozen=True)
class TrainConfig:
    master_seed: int = 0
    text_encoder_id: str = "hashed-ngram-v1"
    canvas_side: int = 32
    max_actions: int = 96
    batch_images: int = 4
    seeds_per_image: int = 8
    iterations: int = 200
    checkpoint_every: int = 50
    gamma: float = 0.99
    baseline_ema: float = 0.1
    entropy_coef: float = 0.01
    grad_clip_norm: float = 5.0
    # 0.01ではAdam初回で種別logitが約1.8動き方策が崩れた(design_trainer.md 4.3節)。
    learning_rate: float = 0.001
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    softmax_temperature: float = 1.0
    stroke_samples: int = 12
    stroke_grid: int = 32
    # 始点を粗い格子(stroke_grid//stroke_fine)とマス内の位置(stroke_fine)の2段階で選ぶ。1は従来どおり
    stroke_fine: int = 1
    stroke_max_segments: int = 4
    stroke_lengths: tuple[int, ...] = DEFAULT_LENGTHS
    tail_length: int = 8
    summary_side: int = 8
    # 0なら線形(従来)。1以上なら特徴からtanhの隠れ層(この幅)を作り、特徴と連結して各headへ渡す。
    policy_hidden: int = 0
    # text_conditionの倍率。1なら従来。単位ベクトルのtextは各画素特徴より小さく、方策がpromptを使わない対策(12.13)
    text_gain: float = 1.0
    # 方策勾配の計算先。auto=CUDAがあればGPU(無ければtorchのCPU、torch無しならNumPy)。numpy=従来のサンプルごとのループ。
    # 結果は数値誤差の範囲で同じなのでconfig_hashには入れない
    update_device: str = "auto"
    # Trueならtextと工程one-hotの外積を特徴へ足す(工程ごとにtextの効きを変える。M5「textを使う」の改善案)。既定のFalseは従来どおり
    text_stage_interaction: bool = False
    # Trueなら工程ごとに筆の太さの範囲を絞る(ラフ・下塗りは太く、線・影・仕上げは細く)。既定のFalseは従来どおり
    size_stage_mask: bool = False
    reward: RewardConfig = field(default_factory=RewardConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)

    # {
    #   責務: [__post_init__: 数値設定の範囲を検証する]
    #   エラー: [ValueError: 範囲外・非有限・空のID]
    # }
    def __post_init__(self) -> None:
        if not self.text_encoder_id:
            raise ValueError("text_encoder_idは空にできません")
        for name in (
            "canvas_side", "max_actions", "batch_images", "seeds_per_image",
            "iterations", "checkpoint_every", "stroke_samples", "tail_length", "summary_side",
            "stroke_grid", "stroke_fine", "stroke_max_segments",
        ):  # fmt: skip
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name}は1以上の整数にしてください")
        if not isinstance(self.policy_hidden, int) or self.policy_hidden < 0:
            raise ValueError("policy_hiddenは0以上の整数にしてください")
        _require_finite("text_gain", self.text_gain)
        if self.text_gain <= 0:
            raise ValueError("text_gainは正の数にしてください")
        if self.update_device not in ("auto", "cuda", "cpu", "numpy"):
            raise ValueError("update_deviceはauto/cuda/cpu/numpyのどれかにしてください")
        if self.stroke_samples < 2:
            raise ValueError("stroke_samplesは2以上にしてください")
        # 型・範囲の検証はStrokeShapeが行う(整数でない値は上のループで拒否済み)。
        object.__setattr__(self, "stroke_lengths", tuple(self.stroke_lengths))
        shape = self.stroke_shape
        if shape.max_segments + 1 > self.stroke_samples:
            raise ValueError(
                f"stroke_max_segments+1({shape.max_segments + 1})は"
                f"stroke_samples({self.stroke_samples})以下にしてください"
            )
        for name in (
            "gamma", "baseline_ema", "entropy_coef", "grad_clip_norm", "learning_rate",
            "adam_beta1", "adam_beta2", "softmax_temperature",
        ):  # fmt: skip
            _require_finite(name, getattr(self, name))
        if not 0 < self.gamma <= 1 or not 0 < self.baseline_ema <= 1:
            raise ValueError("gammaとbaseline_emaは(0,1]にしてください")
        if not (0 <= self.adam_beta1 < 1 and 0 <= self.adam_beta2 < 1):
            raise ValueError("adamのbetaは[0,1)にしてください")
        if self.entropy_coef < 0 or self.grad_clip_norm <= 0 or self.learning_rate <= 0:
            raise ValueError("entropy_coefは0以上、grad_clip_normとlearning_rateは正にしてください")
        if self.softmax_temperature <= 0:
            raise ValueError("softmax_temperatureは正にしてください")

    # {
    #   責務: [max_attempts: attempt上限を契約どおり max(100, 5*max_actions) で返す]
    #   戻り値: [上限: attempt上限]
    # }
    @property
    def max_attempts(self) -> int:
        return max(100, 5 * self.max_actions)

    # {
    #   責務: [stroke_shape: ストローク表現の構成(格子・最大線分数・長さ段階)を返す]
    # }
    @property
    def stroke_shape(self) -> StrokeShape:
        return StrokeShape(
            self.stroke_grid, self.stroke_max_segments, self.stroke_lengths, self.stroke_fine
        )

    # {
    #   責務: [to_dict: 全項目をJSON互換の辞書にする]
    #   戻り値: [data: ExperimentRecord.configへ入れる辞書]
    # }
    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["stroke_lengths"] = list(self.stroke_lengths)
        if not self.policy_hidden:
            del data["policy_hidden"]  # 線形は従来のconfig_hashを保つ
        if self.stroke_fine == 1:
            del data["stroke_fine"]  # 従来の始点(1段階)なら従来のconfig_hashを保つ
        if self.text_gain == 1.0:
            del data["text_gain"]  # 既定なら従来のconfig_hashを保つ
        del data["update_device"]  # 計算先は結果を変えないのでハッシュに含めない
        if not self.text_stage_interaction:
            del data["text_stage_interaction"]  # 既定なら従来のconfig_hashを保つ
        if not self.size_stage_mask:
            del data["size_stage_mask"]  # 既定なら従来のconfig_hashを保つ
        data["curriculum"]["stage_counts"] = list(self.curriculum.stage_counts)
        data["curriculum"]["iterations_per_stage"] = list(self.curriculum.iterations_per_stage)
        weights = dict(self.reward.training_weights)
        for late_component in ("text_attr", "text_align"):
            if weights.get(late_component) == 0.0:
                del weights[
                    late_component
                ]  # 後から足した記録専用成分は、0なら従来のconfig_hashを保つ
        if data["reward"].get("semantic_model_dir") == "models/siglip2-base":
            del data["reward"]["semantic_model_dir"]  # 既定の場所なら従来のconfig_hashを保つ
        data["reward"]["training_weights"] = weights
        return data

    # {
    #   責務: [from_dict: to_dictの結果から検証付きで復元する]
    #   引数: [data: to_dictの出力]
    #   戻り値: [config: 復元したTrainConfig]
    #   エラー: [ValueError: 未知のキーまたは不正な値]
    # }
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrainConfig:
        values = dict(data)
        reward_raw = dict(values.pop("reward", {}))
        if "training_weights" in reward_raw:
            # 後から足した記録専用成分(text_attr)が無い旧configは、0(記録のみ)で補う
            reward_raw["training_weights"] = {
                "text_attr": 0.0,
                "text_align": 0.0,
                **dict(reward_raw["training_weights"]),
            }
        reward = RewardConfig(**reward_raw)
        curriculum_raw = dict(values.pop("curriculum", {}))
        if "stroke_lengths" in values:
            values["stroke_lengths"] = tuple(values["stroke_lengths"])
        for key in ("stage_counts", "iterations_per_stage"):
            if key in curriculum_raw:
                curriculum_raw[key] = tuple(curriculum_raw[key])
        try:
            return cls(**values, reward=reward, curriculum=CurriculumConfig(**curriculum_raw))
        except TypeError as error:
            raise ValueError(f"TrainConfigに未知のキーがあります: {error}") from error

    # {
    #   責務: [config_hash: 設定のSHA-256を返す(checkpointのconfig_hash用)]
    #   戻り値: [digest: 16進文字列]
    # }
    def config_hash(self) -> str:
        text = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


# {
#   責務: [_require_finite: 数値が有限の実数であることを確認する]
#   エラー: [ValueError: 実数でない、またはNaN/Inf]
# }
def _require_finite(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}は数値にしてください: {value!r}")
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name}は有限の数値にしてください: {value!r}")
