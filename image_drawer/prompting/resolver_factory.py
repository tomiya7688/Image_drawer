"""同梱データ(別名・日本語辞書・同義語)と語彙から、タグ解決器(TagResolver)を組み立てる。

意味検索の索引は、表層(タグ名・別名・同義語・日本語訳)の埋め込みで、作るのに時間がかかる(e5-small CPUで約2.5分)。
キャッシュ(npz)を指定すれば再利用する。埋め込み器を渡さなければ、意味検索なしの解決器になる。
"""

from __future__ import annotations

import json
from pathlib import Path

from image_drawer.prompting.ja_tags import load_dictionary, load_vocab
from image_drawer.prompting.semantic_tags import Embedder, SemanticTagIndex
from image_drawer.prompting.tag_resolver import TagResolver

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_THRESHOLD = 0.88  # e5-smallの類似度は高い値に固まるので、この付近で効く(BGE-M3は0.75付近)
DEFAULT_MARGIN = 0.02


# {
#   責務: [ build_entries: タグごとの表層(タグ名・英語の別名・WordNetの同義語・日本語訳)を集める ]
#   引数: [ vocab: 語彙、aliases: 別名->タグ、synonyms: タグ->同義語、ja: 日本語->タグ ]
#   戻り値: [ entries: タグ -> 表層の並び ]
# }
def build_entries(
    vocab: set[str],
    aliases: dict[str, str],
    synonyms: dict[str, list[str]],
    ja: dict[str, tuple[str, ...]],
) -> dict[str, list[str]]:
    entries: dict[str, list[str]] = {tag: [tag.replace("_", " ")] for tag in vocab}
    for alias, tag in aliases.items():
        if tag in entries:
            entries[tag].append(alias)
    for tag, surfaces in synonyms.items():
        if tag in entries:
            entries[tag] += surfaces
    for word, tags in ja.items():
        if tags and tags[0] in entries:
            entries[tags[0]].append(word)
    return entries


# {
#   責務: [ build_resolver: 同梱データと語彙からTagResolverを作る ]
#   処理: [ 1: 語彙・別名・同義語・日本語辞書を読む 2: 埋め込み器があれば索引を読込(キャッシュ)または作成 3: 解決器を返す ]
#   引数: [ vocab_csvs: selected_tags.csvの並び、embedder: 埋め込み器(省略で意味検索なし)、cache: 索引のnpz、threshold/margin: 確定の条件 ]
#   戻り値: [ resolver: TagResolver ]
# }
def build_resolver(
    vocab_csvs: list[Path],
    embedder: Embedder | None = None,
    cache: Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    margin: float = DEFAULT_MARGIN,
) -> TagResolver:
    vocab: set[str] = set()
    for path in vocab_csvs:
        vocab |= load_vocab(path)
    aliases = json.loads((DATA_DIR / "en_tag_aliases.json").read_text(encoding="utf-8"))
    synonyms = json.loads((DATA_DIR / "en_tag_synonyms.json").read_text(encoding="utf-8"))
    ja = load_dictionary(DATA_DIR / "ja_tag_dictionary.json")
    index: SemanticTagIndex | None = None
    if embedder is not None:
        if cache is not None and cache.is_file():
            index = SemanticTagIndex.load(cache, embedder)
        else:
            index = SemanticTagIndex(embedder, build_entries(vocab, aliases, synonyms, ja))
            if cache is not None:
                index.save(cache)
    return TagResolver(vocab, aliases, ja, index, threshold, margin)
