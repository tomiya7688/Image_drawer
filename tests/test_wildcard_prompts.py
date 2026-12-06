"""ワイルドカード由来の文章の整形と、再現性を確かめる。外部のワイルドカード本体には依存しない。"""

import random

from image_drawer.prompting.tag_resolver import TagResolver
from image_drawer.prompting.wildcard_prompts import clean_prompt, generate_prompts, to_tags


# {
#   責務: [ test_clean_prompt_removes_lora_weight_and_brackets: LoRA指定・重み・括弧・未展開名を除く ]
#   引数: []
#   戻り値: []
# }
def test_clean_prompt_removes_lora_weight_and_brackets() -> None:
    text = "(4k resolution:1.2) detailed,,<lora:X:0.6>, ((brown hair)), __missing__, blue eyes, brown hair"
    assert clean_prompt(text) == ["4k resolution detailed", "brown hair", "blue eyes"]


# {
#   責務: [ test_generate_prompts_is_reproducible_and_restores_random_state: 同じseedで同じ結果。乱数状態を戻す ]
#   引数: []
#   戻り値: []
# }
def test_generate_prompts_is_reproducible_and_restores_random_state() -> None:
    def resolve(template: str) -> str:
        return f"{template}, {random.choice(['red', 'blue', 'green'])} hair, {random.random():.4f}"

    random.seed(123)
    before = random.getstate()
    first = generate_prompts(resolve, ["a", "b"], 6, seed=7)
    assert random.getstate() == before
    assert first == generate_prompts(resolve, ["a", "b"], 6, seed=7)
    assert first != generate_prompts(resolve, ["a", "b"], 6, seed=8)
    assert [p[0] for p in first][:2] == ["a", "b"]  # テンプレートを順に巡回する


# {
#   責務: [ test_to_tags_counts_unresolved_phrases: 語彙にある語句だけタグになり、解決できない数を返す ]
#   引数: []
#   戻り値: []
# }
def test_to_tags_counts_unresolved_phrases() -> None:
    resolver = TagResolver({"brown_hair", "blue_eyes"})
    tags, missed = to_tags(["brown hair", "blue eyes", "antique shop clock"], resolver)
    assert tags == ["brown_hair", "blue_eyes"]
    assert missed == 1


# {
#   責務: [ test_clean_prompt_strips_deep_weight_nesting: 4段以上の入れ子の重み記法も語だけにすることを確かめる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_clean_prompt_strips_deep_weight_nesting() -> None:
    text = "((((brown hair:1.2):1.1):1.1):1.1)"
    assert clean_prompt(text) == ["brown hair"]
