"""ワイルドカードから学習用の文章（タグ列）を大量に作る。

ComfyUI Support Toolsのプロンプト解決API（読み取りのみ）でワイルドカードを展開し、LoRA指定・重み記法・
括弧を取り除いて、WDタガーの語彙にあるタグだけを残す。画像は要らないため、文章だけで描く段階の目標を
無限に作れる。元のワイルドカードは変更しない。

注意: sd_rootは、利用者が明示した信頼できる自分のプロジェクトだけを指定する（そのコードをimportして実行する）。
展開APIは乱数にグローバルのrandomを使うため、generate_promptsは件ごとにseedし、呼出し前の状態へ戻す。
同じプロセスで他のスレッドが乱数を使うと再現性が崩れるので、並行して呼ばない。
重み記法の入れ子は、変化がなくなるまで外す（上限64回。それを超える入れ子は括弧を空白にして語句として扱う）。
"""

from __future__ import annotations

import random
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from image_drawer.prompting.tag_resolver import TagResolver

# 既定のテンプレート。SFWの構成要素だけを組み合わせる（成人向けの項目は含めない）。
DEFAULT_TEMPLATES: tuple[str, ...] = (
    "__random_batch_sfw__",
    "__waifugen15_full_scene__",
    "__girl_hairstyle__, __eyes_color__, __clothes__, __backgrounds__, __lighting_random__",
    "__expression__, __camera_angles__, __colors__, __place__",
)

_LORA = re.compile(r"<[^<>]*>")
_WEIGHT = re.compile(r"\(([^():]*?)(?::[-+]?\d*\.?\d+)?\)")
_BRACKETS = re.compile(r"[\[\]{}()]")
_WILDCARD_LEFT = re.compile(r"__[^_\s][^\s]*?__")


# {
#   責務: [ clean_prompt: 展開済みのpromptから、LoRA指定・重み・括弧を除いた語句の列を作る ]
#   処理: [ 1: <...>を除く 2: (語:1.2)を語へ 3: 括弧を除く 4: 未展開の__名前__を除く 5: カンマで分けて空と重複を除く ]
#   引数: [ text: 展開済みのprompt ]
#   戻り値: [ phrases: 語句の列（出現順、重複なし） ]
# }
def clean_prompt(text: str) -> list[str]:
    text = _LORA.sub(" ", text)
    # 入れ子の重み記法を、変化がなくなるまで外から順に外す（上限は安全のため64回）
    for _ in range(64):
        stripped = _WEIGHT.sub(r"\1", text)
        if stripped == text:
            break
        text = stripped
    text = _BRACKETS.sub(" ", text)
    text = _WILDCARD_LEFT.sub(" ", text)
    seen: dict[str, None] = {}
    for part in text.replace("\n", ",").split(","):
        phrase = " ".join(part.split()).strip()
        if phrase:
            seen.setdefault(phrase, None)
    return list(seen)


# {
#   責務: [ load_sd_resolver: ComfyUI Support Toolsのprompt解決APIを、読み取り専用の関数として読み込む ]
#   処理: [ 1: sd_rootをsys.pathへ追加（一時） 2: resolve_promptを読む 3: テンプレート1つを展開する関数を返す ]
#   引数: [ sd_root: ComfyUI Support Toolsの取得先、wildcard_root: ワイルドカードの置き場 ]
#   戻り値: [ resolve: テンプレート文字列を展開して返す関数 ]
#   エラー: [ ImportError: APIが読めない場合 ]
# }
def load_sd_resolver(sd_root: Path, wildcard_root: Path) -> Callable[[str], str]:
    root = str(sd_root)
    added = root not in sys.path
    if added:
        sys.path.insert(0, root)
    try:
        from src.comfyui_support_tools.applications.wildcard_prompt_resolution.api import (  # noqa: PLC0415
            resolve_prompt,
        )
        from src.comfyui_support_tools.shared.contracts.prompt_resolution_request import (  # noqa: PLC0415
            PromptResolutionRequest,
        )
    finally:
        if added:
            sys.path.remove(root)

    def resolve(template: str) -> str:
        request = PromptResolutionRequest(positive_prompt=template, wildcard_root=wildcard_root)
        return resolve_prompt(request, {}).positive_prompt

    return resolve


# {
#   責務: [ generate_prompts: テンプレートを展開して、文章（語句の列）をcount件作る。同じseedなら同じ結果 ]
#   処理: [ 1: 件ごとにテンプレートを巡回 2: 乱数状態を保存しseedを固定して展開 3: 乱数状態を戻す 4: 語句を整える ]
#   引数: [ resolve: テンプレート展開関数、templates: テンプレートの並び、count: 件数、seed: 乱数の種 ]
#   戻り値: [ prompts: 件ごとの語句の列（空の件は除く） ]
#   副作用: [ なし（グローバル乱数の状態は呼出し前に戻す） ]
# }
def generate_prompts(
    resolve: Callable[[str], str],
    templates: Sequence[str],
    count: int,
    seed: int,
) -> list[list[str]]:
    if not templates or count < 0:
        raise ValueError("templatesは1件以上、countは0以上にしてください")
    saved = random.getstate()
    out: list[list[str]] = []
    try:
        for index in range(count):
            random.seed(f"{seed}:{index}")
            phrases = clean_prompt(resolve(templates[index % len(templates)]))
            if phrases:
                out.append(phrases)
    finally:
        random.setstate(saved)
    return out


# {
#   責務: [ to_tags: 語句をWDタガーの語彙にあるタグへ解決し、解決できなかった語句の割合も返す ]
#   引数: [ phrases: 語句の列、resolver: タグ解決器 ]
#   戻り値: [ result: (タグの列、解決できなかった語句の数) ]
# }
def to_tags(phrases: Sequence[str], resolver: TagResolver) -> tuple[list[str], int]:
    tags: dict[str, None] = {}
    missed = 0
    for phrase in phrases:
        found = resolver.resolve(phrase)
        if not found:
            missed += 1
        for item in found:
            tags.setdefault(item.tag, None)
    return list(tags), missed
