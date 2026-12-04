"""報酬の検定の集計(識別の正確さ・対比点)の試験。モデルは使わない。"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")

_SPEC = importlib.util.spec_from_file_location(
    "validate_rewards", Path(__file__).parents[1] / "scripts" / "validate_rewards.py"
)
validate_rewards = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(validate_rewards)


@pytest.mark.parametrize(
    "scores,expected", [(np.eye(4), 1.0), (np.zeros((4, 4)), 0.5), (-np.eye(4), 0.0)]
)
def test_pairwise_accuracy(scores, expected):
    assert validate_rewards.pairwise_accuracy(scores, list("abcd"))["accuracy"] == expected


def test_pairwise_accuracy_skips_same_prompt():
    scores = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert validate_rewards.pairwise_accuracy(scores, ["a", "a", "b"])["accuracy"] == 1.0


def test_contrast_scores_prefers_image_with_tag():
    probabilities = np.array([[0.9, 0.5], [0.1, 0.5]])
    scores = validate_rewards.contrast_scores(probabilities, [[0], [1]])
    assert scores[0, 0] > scores[1, 0]
    assert scores[0, 1] == pytest.approx(scores[1, 1])


def test_hard_negatives_prefers_overlapping_tags():
    tag_sets = [[1, 2, 3], [1, 2, 4], [7, 8, 9], [1, 2, 3]]
    assert validate_rewards.hard_negatives(tag_sets, k=1)[0] == [1]  # 同じタグ集合の3は除く


def test_measure_hard_uses_only_similar_prompts():
    scores = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    result = validate_rewards.measure(scores, list("abc"), [[1], [0], [0]])
    assert result["hard"]["accuracy"] < result["accuracy"]
