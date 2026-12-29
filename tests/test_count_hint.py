"""学習に必要な画像数の目安(F05)のテスト。"""

import json
from pathlib import Path

import pytest

from image_drawer.dataset.count_hint import MIN_IMAGE_COUNT, TARGET_IMAGE_COUNT, count_hint

_CONTRACT = Path(__file__).parents[1] / "docs" / "developers" / "training_scale_test_v1.json"


# {
#   責務: [
#     test_levels_at_boundaries: 0枚・境界・十分な枚数の段階を確かめる
#   ]
#   処理: [
#     枚数を渡し、段階と保証しない旨の文言を照合する
#   ]
#   引数: [
#     image_count: 入力の枚数
#     level: 期待する段階
#   ]
#   戻り値: []
# }
@pytest.mark.parametrize(
    ("image_count", "level"),
    [
        (0, "insufficient"),
        (9, "insufficient"),
        (10, "adequate"),
        (999, "adequate"),
        (1000, "sufficient"),
        (100_000, "sufficient"),
    ],
)
def test_levels_at_boundaries(image_count: int, level: str) -> None:
    hint = count_hint(image_count)

    assert (hint.image_count, hint.level) == (image_count, level)
    assert "保証するものではありません" in hint.message


# {
#   責務: [
#     test_message_shows_shortage: 次の段階までの不足枚数が文言に出ることを確かめる
#   ]
#   処理: [
#     不足と適正の枚数で文言を照合する
#   ]
#   引数: []
#   戻り値: []
# }
def test_message_shows_shortage() -> None:
    assert "あと7枚" in count_hint(3).message
    assert "あと600枚" in count_hint(400).message


# {
#   責務: [
#     test_negative_count_is_rejected: 負の枚数を拒否することを確かめる
#   ]
#   処理: [
#     ValueErrorの送出を確かめる
#   ]
#   引数: []
#   戻り値: []
# }
def test_negative_count_is_rejected() -> None:
    with pytest.raises(ValueError):
        count_hint(-1)


# {
#   責務: [
#     test_thresholds_match_scale_contract: 定数が規模別テスト仕様の値と一致することを確かめる
#   ]
#   処理: [
#     JSONを読み、smokeの下限と初期目標を比べる
#   ]
#   引数: []
#   戻り値: []
# }
def test_thresholds_match_scale_contract() -> None:
    contract = json.loads(_CONTRACT.read_text(encoding="utf-8"))
    smoke = next(stage for stage in contract["stages"] if stage["id"] == "smoke")

    assert MIN_IMAGE_COUNT == smoke["min_images"]
    assert TARGET_IMAGE_COUNT == contract["initial_recommended_image_count"]


@pytest.mark.parametrize("value", [True, 1.5, float("nan"), "10", None])
def test_non_integer_count_is_rejected(value: object) -> None:
    with pytest.raises(TypeError):
        count_hint(value)


def test_dataset_summary_guidance_uses_registered_count():
    from image_drawer.gui.dataset_panel import DatasetSummary

    summary = DatasetSummary(10, {}, "hash", "tag", "caption", 0, ())
    assert summary.count_guidance == count_hint(10).message
