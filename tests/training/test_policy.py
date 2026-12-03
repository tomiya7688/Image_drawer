"""Policy・action_codec・target隔離の契約テスト(設計書8.1・8.2節)。"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import pathlib
import typing

import pytest

np = pytest.importorskip("numpy")

from image_drawer.drawing import DrawingAction, Engine  # noqa: E402
from image_drawer.drawing.stage import Budget, StageController, judge_style_intent  # noqa: E402
from image_drawer.training import TrainConfig  # noqa: E402
from image_drawer.training import action_codec as codec  # noqa: E402
from image_drawer.training import policy as policy_module  # noqa: E402
from image_drawer.training.observation import ObservationBuilder  # noqa: E402
from image_drawer.training.policy import ParametricPolicy, PolicySample  # noqa: E402
from image_drawer.training.policy_features import build_features  # noqa: E402
from image_drawer.training.policy_params import masked_softmax  # noqa: E402

PACKAGE = pathlib.Path(policy_module.__file__).parent
POLICY_SIDE_MODULES = (
    "policy.py",
    "observation.py",
    "action_codec.py",
    "text_encoder.py",
    "policy_params.py",
    "stroke_geometry.py",
    "policy_features.py",
    "image_ops.py",
)
FORBIDDEN_TYPE_NAMES = {
    "RewardTarget",
    "TargetFeatures",
    "RewardBreakdown",
    "RewardEvaluator",
    "PolicyInput",
    "TrialReward",
}


def make_observation(side: int = 16):
    engine = Engine(side, side, seed=1)
    budget = Budget(24)
    controller = StageController(engine, judge_style_intent("test"), budget)
    text = np.linspace(-1, 1, 8, dtype=np.float32)
    observation = ObservationBuilder(tail_length=8, summary_side=4).build(
        text, controller, engine, budget
    )
    return observation, controller, engine


def make_policy(side: int = 16, seed: int = 0, hidden: int = 0) -> ParametricPolicy:
    config = TrainConfig(canvas_side=side, summary_side=4, max_actions=24, policy_hidden=hidden)
    return ParametricPolicy(config, 8, np.random.default_rng(seed))


def _expand_type_names(annotation: object, seen: set[object]) -> set[str]:
    names: set[str] = set()
    if annotation in seen:
        return names
    seen.add(annotation)
    for argument in typing.get_args(annotation):
        names |= _expand_type_names(argument, seen)
    name = getattr(annotation, "__name__", None)
    if name:
        names.add(name)
    if dataclasses.is_dataclass(annotation) and isinstance(annotation, type):
        for hint in typing.get_type_hints(annotation).values():
            names |= _expand_type_names(hint, seen)
    return names


def test_policy_act_signature_excludes_reward_target() -> None:
    names: set[str] = set()
    for function in (ParametricPolicy.act, policy_module.DrawingPolicy.act):
        for hint in typing.get_type_hints(function).values():
            names |= _expand_type_names(hint, set())
    assert {"Observation", "PolicyDecision", "Generator"} <= names
    assert not names & FORBIDDEN_TYPE_NAMES


def _imported_modules(path: pathlib.Path) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
            modules |= {f"{node.module}.{alias.name}" for alias in node.names}
    return modules


def test_policy_modules_do_not_import_dataset_or_reward() -> None:
    banned_parts = ("dataset", "reward", "rollout", "evaluation", "trainer", "integrity")
    for filename in POLICY_SIDE_MODULES:
        for module in _imported_modules(PACKAGE / filename):
            parts = module.split(".")
            assert not any(part.startswith(banned_parts) for part in parts), (filename, module)
            assert parts[:2] != ["image_drawer", "steps"] and parts[:2] != ["image_drawer", "gui"]


def test_policy_act_performs_no_file_io(monkeypatch: pytest.MonkeyPatch) -> None:
    observation, _controller, _engine = make_observation()
    policy = make_policy()

    def forbidden(*args, **kwargs):
        raise AssertionError("act中にファイルを開いてはいけません")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(pathlib.Path, "open", forbidden)
    assert policy.act(observation, np.random.default_rng(0)).action.actor == "model"


def test_policy_same_seed_same_action() -> None:
    observation, _c, _e = make_observation()
    policy = make_policy()
    first = policy.act(observation, np.random.default_rng(5))
    second = policy.act(observation, np.random.default_rng(5))
    assert first.action == second.action and first.sample.choice == second.sample.choice
    actions = {repr(policy.act(observation, np.random.default_rng(s)).action) for s in range(30)}
    assert len(actions) > 1


def test_policy_masks_kinds_by_stage() -> None:
    observation, _c, _e = make_observation()
    assert codec.legal_kinds("rough") == codec.ACTION_KINDS
    assert codec.legal_kinds("finish") == ()
    mask = codec.kind_mask(observation)
    # 初期状態は道具が未選択なので、選択系3種別だけが合法(詳細はtest_legal_mask.py)。
    assert mask.tolist() == [True, True, True, False, False, False]
    # 選べるレイヤーが無ければselect_layerの確率は厳密に0。
    no_layers = dataclasses.replace(observation, layer_summary=())
    mask = codec.kind_mask(no_layers)
    assert not mask[codec.ACTION_KINDS.index("select_layer")]
    probabilities = masked_softmax(np.zeros(6), mask)
    assert probabilities[codec.ACTION_KINDS.index("select_layer")] == 0.0
    policy = make_policy()
    for seed in range(40):
        decision = policy.act(no_layers, np.random.default_rng(seed))
        assert decision.action.type != "select_layer"
    # 工程finishでは選べる種別が無く、例外になる。
    with pytest.raises(ValueError):
        policy.act(dataclasses.replace(observation, stage_id="finish"), np.random.default_rng(0))


def _samples(policy: ParametricPolicy) -> list[PolicySample]:
    observation, _c, _e = make_observation()
    features = build_features(observation)
    # 勾配の数式の検査なので、種別は全て選べるマスクにする(実際のマスクはtest_legal_mask.py)。
    kinds, layers = np.ones(6, dtype=bool), codec.layer_mask(observation)
    choices = [
        codec.ActionChoice(0, layer_index=0),
        codec.ActionChoice(1, color_id=17),
        codec.ActionChoice(2, brush_index=3),
        codec.ActionChoice(3, size_level=4, opacity_level=7),
        codec.ActionChoice(
            4,
            stroke_mode=0,
            stroke_start=5 * 32 + 7,
            stroke_segments=3,
            stroke_dirs=(3, 0, 14),
            stroke_lens=(2, 1, 4),
        ),  # fmt: skip
        codec.ActionChoice(5),
    ]
    return [PolicySample(features, "rough", kinds, layers, c) for c in choices]


@pytest.mark.parametrize("hidden", [0, 6])
def test_policy_gradient_matches_finite_difference(hidden: int) -> None:
    policy = make_policy(hidden=hidden)
    assert ("trunk" in policy.params) == bool(hidden)
    rng = np.random.default_rng(1)
    for sample in _samples(policy):
        grads = policy.new_grads()
        base = policy.accumulate_log_prob_grad(sample, 1.0, grads)
        entropy_grads = policy.new_grads()
        policy.accumulate_entropy_grad(sample, 1.0, entropy_grads)
        for name, array in policy.params.items():
            for _ in range(10 if name == "trunk" else 6):
                index = tuple(rng.integers(0, size) for size in array.shape)
                original = array[index]
                numeric = []
                for delta in (1e-5, -1e-5):
                    array[index] = original + delta
                    probe = policy.new_grads()
                    logp = policy.accumulate_log_prob_grad(sample, 0.0, probe)
                    entropy = policy.accumulate_entropy_grad(sample, 0.0, policy.new_grads())
                    numeric.append((logp, entropy))
                array[index] = original
                assert (numeric[0][0] - numeric[1][0]) / 2e-5 == pytest.approx(
                    grads.arrays[name][index], abs=1e-6
                ), name
                assert (numeric[0][1] - numeric[1][1]) / 2e-5 == pytest.approx(
                    entropy_grads.arrays[name][index], abs=1e-6
                ), name
        assert base <= 0.0 + 1e9  # log確率が有限であること
        assert np.isfinite(base)


def test_action_codec_roundtrips_through_engine() -> None:
    observation, controller, engine = make_observation(side=16)
    config = TrainConfig(canvas_side=16, summary_side=4, max_actions=24)
    # 始点マス(0,0)・(31,31)・中央から、端いっぱいまで進む選択を含める。
    stroke = lambda cell, dirs, lens: codec.ActionChoice(  # noqa: E731
        4, stroke_mode=0, stroke_start=cell, stroke_segments=len(dirs),
        stroke_dirs=dirs, stroke_lens=lens,
    )  # fmt: skip
    choices = [
        codec.ActionChoice(0, layer_index=0),
        codec.ActionChoice(1, color_id=255),
        codec.ActionChoice(2, brush_index=9),
        codec.ActionChoice(2, brush_index=0),
        codec.ActionChoice(3, size_level=18, opacity_level=10),
        codec.ActionChoice(3, size_level=0, opacity_level=0),
        stroke(0, (0,), (5,)),
        stroke(31 * 32 + 31, (8,), (5,)),
        stroke(16 * 32 + 16, (1, 0, 15, 0), (2, 3, 1, 2)),
        codec.ActionChoice(5),
    ]
    for choice in choices:
        action = codec.decode_action(
            choice, observation, 16, config.stroke_samples, 5, config.stroke_shape
        )
        result = controller.propose(action)
        if action.type == "stroke_v2":
            assert result.accepted, result.reason
        if action.type in ("select_layer", "select_color", "set_brush_params"):
            assert result.accepted, result.reason
    shape = config.stroke_shape
    samples = codec.build_stroke_samples([(0, 0), (13, 0)], shape, 16, 12, 5)
    assert samples[0]["time_us"] == 0 and 0 < samples[0]["x_q8"] < 15 * 256 // shape.grid
    samples = codec.build_stroke_samples([(31, 31), (18, 31)], shape, 16, 12, 5)
    assert samples[0]["x_q8"] == samples[0]["y_q8"] <= 15 * 256
    assert engine.state.history  # 実Engineに受理されたイベントが記録される


def test_action_codec_rejects_out_of_range_indices() -> None:
    observation, _c, _e = make_observation()

    def decode(choice):
        return codec.decode_action(choice, observation, 16, 6, 5)

    for bad in (
        codec.ActionChoice(1, color_id=256),
        codec.ActionChoice(1, color_id=-1),
        codec.ActionChoice(2, brush_index=12),
        codec.ActionChoice(3, size_level=19, opacity_level=0),
        codec.ActionChoice(3, size_level=0, opacity_level=11),
        codec.ActionChoice(0, layer_index=16),
        codec.ActionChoice(0, layer_index=5),
        codec.ActionChoice(0),
        codec.ActionChoice(4),
        codec.ActionChoice(9),
    ):
        with pytest.raises(ValueError):
            decode(bad)


def test_policy_state_dict_roundtrip_and_rejects_bad_shapes() -> None:
    policy, other = make_policy(seed=0), make_policy(seed=1)
    assert policy.params_sha256() != other.params_sha256()
    other.load_state_dict(policy.state_dict())
    assert policy.params_sha256() == other.params_sha256()
    broken = policy.state_dict()
    broken["kind"] = broken["kind"][:, :-1]
    with pytest.raises(ValueError):
        other.load_state_dict(broken)
    assert isinstance(DrawingAction("advance_stage", {}), DrawingAction)


def test_action_codec_rejects_non_finite_and_invalid_arguments() -> None:
    observation, _c, _e = make_observation()
    shape, path = codec.StrokeShape(), [(0, 0), (5, 0)]
    for side in (0, -1):
        with pytest.raises(ValueError):
            codec.build_stroke_samples(path, shape, side, 6, 5)
        with pytest.raises(ValueError):
            codec.decode_action(codec.ActionChoice(5), observation, side, 6, 5)
    with pytest.raises(ValueError):
        codec.build_stroke_samples(path, shape, 16, 6, 11)
    for bad_path in ([(0, 0)], [(0, 0), (32, 0)], [(0, 0)] * 6):
        with pytest.raises(ValueError):
            codec.build_stroke_samples(bad_path, shape, 16, 12, 5)
    assert codec.decode_action(codec.ActionChoice(1, color_id=len(codec.PALETTE) - 1),
                               observation, 16, 6, 5).payload["color_id"] == 255  # fmt: skip
    with pytest.raises(ValueError):
        codec.decode_action(
            codec.ActionChoice(1, color_id=len(codec.PALETTE)), observation, 16, 6, 5
        )


def test_action_codec_rejects_masked_layer_selection() -> None:
    observation, _c, _e = make_observation()
    hidden = dataclasses.replace(observation.layer_summary[0], visible=False)
    masked = dataclasses.replace(observation, layer_summary=(hidden,))
    with pytest.raises(ValueError):
        codec.decode_action(codec.ActionChoice(0, layer_index=0), masked, 16, 6, 5)


def test_hidden_policy_has_own_version_and_default_config_hash_is_unchanged() -> None:
    linear, mlp = make_policy(), make_policy(hidden=6)
    assert linear.policy_version == "parametric-softmax-stroke-v2"
    assert mlp.policy_version == "parametric-softmax-stroke-mlp-v1"
    assert "policy_hidden" not in TrainConfig().to_dict()
    assert TrainConfig(policy_hidden=6).to_dict()["policy_hidden"] == 6
    with pytest.raises(ValueError):
        TrainConfig(policy_hidden=-1)


# {"責務": "text x 工程の外積特徴の次元・中身・既定の互換性を確かめる", "処理": ["1: 既定は従来の次元と同じ", "2: 有効時は末尾にtext(倍率後)と工程one-hotの外積が付く"], "引数": [], "戻り値": []}
def test_text_stage_interaction_features() -> None:
    from image_drawer.training.config import STAGE_IDS
    from image_drawer.training.policy_features import feature_dim

    observation, _c, _e = make_observation()
    SIDE = int(round((observation.canvas_summary.size / 3) ** 0.5))
    base = build_features(observation, 2.0)
    with_ti = build_features(observation, 2.0, True)
    text_dim = observation.text_condition.shape[0]
    assert len(base) == feature_dim(text_dim, SIDE)
    assert (
        len(with_ti) == feature_dim(text_dim, SIDE, True) == len(base) + text_dim * len(STAGE_IDS)
    )
    assert np.array_equal(with_ti[: len(base)], base)
    block = with_ti[len(base) :].reshape(len(STAGE_IDS), text_dim)
    stage = STAGE_IDS.index(observation.stage_id)
    assert np.allclose(block[stage], observation.text_condition * 2.0)
    assert not np.any(np.delete(block, stage, axis=0))
