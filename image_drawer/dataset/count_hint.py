"""画像の枚数から、学習の目安(不足・適正・十分)を返す。目安は案内で、品質の保証ではない。"""

from __future__ import annotations

from dataclasses import dataclass

# 値の根拠は docs/developers/training_scale_test_v1.json (smokeの下限と初期目標)
MIN_IMAGE_COUNT = 10
TARGET_IMAGE_COUNT = 1000

_DISCLAIMER = "これは目安で、学習の品質を保証するものではありません。"


# {
#   責務: [
#     CountHint: 画像の枚数に対する学習の目安を保持する
#   ]
#   フィールド: [
#     image_count: 判定に使った枚数
#     level: "insufficient"(不足)、"adequate"(適正)、"sufficient"(十分)
#     message: 利用者向けの日本語の説明
#   ]
# }
@dataclass(frozen=True, slots=True)
class CountHint:
    image_count: int
    level: str
    message: str


# {
#   責務: [
#     count_hint: 画像の枚数を3段階の目安に分ける
#   ]
#   処理: [
#     1: 10枚未満は不足、10枚以上1000枚未満は適正、1000枚以上は十分とする
#     2: 不足と適正では、次の段階までに足りない枚数を文言に含める
#   ]
#   引数: [
#     image_count: 学習に使う画像の枚数。数え方は呼び出し元が決める
#   ]
#   戻り値: [
#     hint: 段階と文言を持つCountHint
#   ]
#   エラー: [
#     ValueError: image_countが負
#   ]
# }
def count_hint(image_count: int) -> CountHint:
    if type(image_count) is not int:
        raise TypeError("image_count must be an integer")
    if image_count < 0:
        raise ValueError("image_count must not be negative")
    if image_count < MIN_IMAGE_COUNT:
        level = "insufficient"
        message = (
            f"不足: 画像は{image_count}枚です。"
            f"動作確認の計画値まで、あと{MIN_IMAGE_COUNT - image_count}枚です。"
        )
    elif image_count < TARGET_IMAGE_COUNT:
        level = "adequate"
        message = (
            f"動作確認の計画下限に到達: 画像は{image_count}枚です。"
            f"初期目標の{TARGET_IMAGE_COUNT}枚には、あと{TARGET_IMAGE_COUNT - image_count}枚です。"
        )
    else:
        level = "sufficient"
        message = f"初期目標に到達: 画像は{image_count}枚で、計画値の{TARGET_IMAGE_COUNT}枚に届いています。"
    return CountHint(image_count=image_count, level=level, message=message + _DISCLAIMER)
