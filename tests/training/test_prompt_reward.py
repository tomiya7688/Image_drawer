"""promptの色と描画の一致を採点するRewardのテスト。"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from image_drawer.training import REWARD_COMPONENTS, RewardConfig  # noqa: E402
from image_drawer.training.prompt_reward import (  # noqa: E402
    color_adherence,
    color_shares_of,
    prompt_colors,
)

RED, BLUE = (220 / 255, 40 / 255, 40 / 255), (50 / 255, 80 / 255, 220 / 255)


def _canvas(color: tuple[float, float, float] | None, side: int = 16) -> "np.ndarray":
    rgb = np.ones((side, side, 3))
    if color is not None:
        rgb[4:12, 4:12] = color  # 面積の25%
    return rgb


def test_prompt_colors_normalises_languages_and_aliases() -> None:
    assert prompt_colors("白と赤が中心の正方形の画像") == {"white", "red"}
    assert prompt_colors("a blue square, golden") == {"blue"} or prompt_colors("a Blue square") == {
        "blue"
    }
    assert prompt_colors("金髪の少女") == {"yellow"}
    assert prompt_colors("関係のない文") == set()


def test_color_shares_sum_to_one() -> None:
    assert sum(color_shares_of(_canvas(RED)).values()) == pytest.approx(1.0)


def test_adherence_rewards_the_named_color_and_penalises_other_colors() -> None:
    prompt = "白と赤が中心の正方形の画像"
    right, wrong, blank = (
        color_adherence(_canvas(RED), prompt),
        color_adherence(_canvas(BLUE), prompt),
        color_adherence(_canvas(None), prompt),
    )
    assert right == pytest.approx(1.0)
    assert wrong < 0 < right  # 名指しされていない青は減点、赤の不在は加点なし
    assert blank == pytest.approx(0.0)  # 白紙は、描いた分の加点も減点も無い
    assert color_adherence(_canvas(RED), "関係のない文") == 0.0  # 色の指定が無ければ採点しない


def test_text_attr_is_a_registered_record_only_component() -> None:
    assert "text_attr" in REWARD_COMPONENTS
    assert RewardConfig().training_weights["text_attr"] == 0.0


def test_old_config_without_text_attr_keeps_its_hash() -> None:
    from image_drawer.training import TrainConfig

    data = TrainConfig().to_dict()
    assert "text_attr" not in data["reward"]["training_weights"]  # 0なら従来と同じ辞書
    restored = TrainConfig.from_dict(data)
    assert restored.reward.training_weights["text_attr"] == 0.0
    assert restored.config_hash() == TrainConfig().config_hash()


def test_text_gain_scales_text_features_and_keeps_default_hash() -> None:
    from image_drawer.training import TrainConfig
    from image_drawer.training.policy_features import build_features

    assert "text_gain" not in TrainConfig().to_dict()
    boosted = TrainConfig(text_gain=4.0)
    assert TrainConfig.from_dict(boosted.to_dict()).text_gain == 4.0
    assert boosted.config_hash() != TrainConfig().config_hash()
    with pytest.raises(ValueError):
        TrainConfig(text_gain=0.0)
    assert build_features.__defaults__ == (1.0, False)
