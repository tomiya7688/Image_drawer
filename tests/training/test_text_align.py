"""text_align(文章と絵の一致)の報酬成分を、偽のスコアラーで固定する。"""

from __future__ import annotations

import json

import pytest

from image_drawer.training import RewardConfig, TrainConfig
from image_drawer.training.perceptual import prompt_tags


# {"責務": "区分つきの日本語プロンプトから英語のタグだけを取り出す"}
def test_prompt_tags_extracts_english_tags():
    prompt = "灰色と桃が中心の縦長の画像。明るい。人物: 1girl, solo。髪: grey hair, long hair。背景: bookshelf"
    assert prompt_tags(prompt) == "1girl, solo, grey hair, long hair, bookshelf"
    assert prompt_tags("タグの無い文") == "タグの無い文"


# {"責務": "text_alignの重みが0なら従来の設定ハッシュと同じで、正なら変わる"}
def test_text_align_keeps_config_hash_when_zero():
    base = TrainConfig()
    weights = {**base.reward.training_weights, "text_align": 0.0}
    same = TrainConfig(reward=RewardConfig(training_weights=weights))
    assert same.config_hash() == base.config_hash()
    on = TrainConfig(reward=RewardConfig(training_weights={**weights, "text_align": 1.0}))
    assert on.config_hash() != base.config_hash()


# {"責務": "text_alignを含む設定が、JSONを経由して復元できる"}
def test_text_align_roundtrips_through_json():
    weights = {**TrainConfig().reward.training_weights, "text_align": 0.5}
    config = TrainConfig(reward=RewardConfig(training_weights=weights))
    restored = TrainConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    assert restored.reward.training_weights["text_align"] == pytest.approx(0.5)
    old = TrainConfig.from_dict({"canvas_side": 32})
    assert old.reward.training_weights["text_align"] == 0.0
