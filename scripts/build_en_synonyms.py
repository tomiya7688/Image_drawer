"""WordNetから、タグ名の英語の同義語表(タグ -> 表層の並び)を作る。意味検索の索引の表層を増やすために使う。

対象は1〜2語のタグ。末尾の語の第1語義(名詞、無ければ動詞・形容詞)の見出し語だけを使い、多義語の雑音を抑える。
語彙にある別のタグ名と同じ見出し語は除く(別のタグだから)。-ingの語は動詞の原形にも当てる。
使い方: python scripts/build_en_synonyms.py --vocab <selected_tags.csv>... --nltk-dir <dir> --out <json>
WordNet(Princeton、寛容なライセンス)は --nltk-dir へ取得する。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


# {
#   責務: [ build: 語彙のタグごとにWordNetの同義語を集める ]
#   処理: [ 1: 語彙を読む 2: 1〜2語のタグの末尾の語で第1語義の見出し語を集める 3: 語彙にあるタグ名・自身を除く ]
#   引数: [ vocab: タグ名の集合、nltk_dir: WordNetデータの置き場 ]
#   戻り値: [ table: タグ -> 同義語(空白形式)の並び ]
# }
def build(vocab: set[str], nltk_dir: Path) -> dict[str, list[str]]:
    import nltk

    nltk.download("wordnet", download_dir=str(nltk_dir), quiet=True)
    nltk.data.path.insert(0, str(nltk_dir))
    from nltk.corpus import wordnet as wn

    names = {t.replace("_", " ") for t in vocab}
    table: dict[str, list[str]] = {}
    for tag in sorted(vocab):
        words = tag.replace("_", " ").split()
        if not 1 <= len(words) <= 2 or not all(w.isalpha() for w in words):
            continue
        head = words[-1]
        lemmas: list[str] = []
        for candidate in (head, wn.morphy(head, wn.VERB) or head):
            for pos in (wn.NOUN, wn.VERB, wn.ADJ):
                synsets = wn.synsets(candidate, pos=pos)
                if synsets:
                    lemmas += [n.replace("_", " ") for n in synsets[0].lemma_names()]
                    break
        surfaces = []
        for lemma in dict.fromkeys(lemmas):
            full = " ".join([*words[:-1], lemma]) if len(words) == 2 else lemma
            if full not in names and full != " ".join(words) and full.lower() == full:
                surfaces.append(full)
        if surfaces:
            table[tag] = surfaces
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", nargs="+", required=True)
    parser.add_argument("--nltk-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    vocab: set[str] = set()
    for path in args.vocab:
        with Path(path).open(encoding="utf-8", newline="") as handle:
            vocab |= {row["name"] for row in csv.DictReader(handle)}
    table = build(vocab, Path(args.nltk_dir))
    Path(args.out).write_text(
        json.dumps(table, ensure_ascii=False, indent=0, separators=(",", ":")), encoding="utf-8"
    )
    print(f"{len(table)}タグ、表層{sum(len(v) for v in table.values())}件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
