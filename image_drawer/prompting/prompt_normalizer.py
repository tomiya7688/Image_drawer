"""文章のpromptを、学習時と同じ形(アンダースコアつきタグを ", " でつないだ文字列)へ直す。

学習の text 条件は Tagger が返すタグ列で作られている。人が書いた日本語・英語の文章をそのまま符号化すると
学習と形が違い、条件が効かない。ここで TagResolver を通して同じ形にそろえる。
"""

from __future__ import annotations

from collections.abc import Callable

from image_drawer.prompting.tag_resolver import TagResolver


# {
#   責務: [ normalize_prompt: 文章をタグ列の文字列にする。1つも解決できなければ原文を返す(情報を捨てない) ]
#   処理: [ 1: TagResolverで解決 2: タグ名を ", " でつなぐ 3: 空なら原文 ]
#   引数: [ prompt: 利用者の文章、resolver: タグ解決器 ]
#   戻り値: [ text: 方策へ渡す文字列 ]
# }
def normalize_prompt(prompt: str, resolver: TagResolver) -> str:
    tags = [item.tag for item in resolver.resolve(prompt)]
    return ", ".join(tags) if tags else prompt


# {
#   責務: [ make_transform: generate_episode の prompt_transform に渡せる関数を作る ]
#   引数: [ resolver: タグ解決器 ]
#   戻り値: [ transform: 文章->タグ列の関数 ]
# }
def make_transform(resolver: TagResolver) -> Callable[[str], str]:
    return lambda prompt: normalize_prompt(prompt, resolver)
