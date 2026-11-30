"""タグ解決(語彙・別名・日本語辞書・意味検索)を、正解つきの例文で評価する。

使い方:
  python scripts/tag_resolver_eval.py --vocab <selected_tags.csv>... --embedder none|e5|bge-m3|qwen3 [--thresholds 0.7 0.8 0.9]
正解データ: tests/prompting/data/tag_resolver_gold.json(文 -> 正解タグ)。結果は適合率・再現率・F1。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from image_drawer.prompting.embedders import E5OnnxEmbedder, HfEmbedder
from image_drawer.prompting.ja_tags import load_dictionary, load_vocab
from image_drawer.prompting.resolver_factory import build_entries
from image_drawer.prompting.semantic_tags import SemanticTagIndex
from image_drawer.prompting.tag_resolver import TagResolver

DATA = Path(__file__).resolve().parent.parent / "image_drawer" / "prompting" / "data"
GOLD = (
    Path(__file__).resolve().parent.parent
    / "tests"
    / "prompting"
    / "data"
    / "tag_resolver_gold.json"
)


def _embedder(name: str, e5_dir: str):
    if name == "e5":
        return E5OnnxEmbedder(e5_dir or None)
    if name == "bge-m3":
        return HfEmbedder("BAAI/bge-m3", pooling="cls")
    if name == "qwen3":
        return HfEmbedder("Qwen/Qwen3-Embedding-0.6B", pooling="last")
    return None


# {
#   責務: [ main: 語彙から索引を作り(キャッシュあり)、閾値ごとに正解データでの適合率・再現率を出す ]
# }
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab", nargs="+", required=True)
    parser.add_argument("--embedder", default="none")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.8])
    parser.add_argument("--margin", type=float, default=0.02)
    parser.add_argument("--cache", default="")
    parser.add_argument(
        "--e5-dir", default="", help="multilingual-e5-small-onnxのディレクトリ(e5のとき)"
    )
    parser.add_argument(
        "--synonyms", default="", help="build_en_synonyms.pyの出力(索引の表層を増やす)"
    )
    parser.add_argument("--gold", default="", help="正解データのJSON(省略で調整用の既定)")
    parser.add_argument("--report", default="", help="不一致の例をUTF-8で書き出すファイル")
    parser.add_argument("--show", action="store_true", help="例文ごとの出力も表示する")
    args = parser.parse_args()
    vocab: set[str] = set()
    for path in args.vocab:
        vocab |= load_vocab(Path(path))
    aliases = json.loads((DATA / "en_tag_aliases.json").read_text(encoding="utf-8"))
    ja = load_dictionary(DATA / "ja_tag_dictionary.json")
    embedder = _embedder(args.embedder, args.e5_dir)
    index = None
    if embedder is not None:
        started = time.time()
        cache = Path(args.cache) if args.cache else None
        if cache and cache.is_file():
            index = SemanticTagIndex.load(cache, embedder)
        else:
            synonyms = (
                json.loads(Path(args.synonyms).read_text(encoding="utf-8")) if args.synonyms else {}
            )
            entries = build_entries(vocab, aliases, synonyms, ja)
            index = SemanticTagIndex(embedder, entries)
            if cache:
                index.save(cache)
        print(f"索引: {args.embedder} {time.time() - started:.0f}秒", flush=True)
    gold = json.loads((Path(args.gold) if args.gold else GOLD).read_text(encoding="utf-8"))
    invalid = {t for _, tags in gold for t in tags if t not in vocab}
    if invalid:
        print("語彙にない正解タグ(評価から除く):", sorted(invalid))
    report_lines: list[str] = []
    for threshold in args.thresholds if index else [0.0]:
        resolver = TagResolver(vocab, aliases, ja, index, threshold, args.margin)
        tp = fp = fn = 0
        for text, tags in gold:
            want = {t for t in tags if t in vocab}
            got = {r.tag for r in resolver.resolve(text)}
            tp, fp, fn = tp + len(want & got), fp + len(got - want), fn + len(want - got)
            if args.report and want != got:
                report_lines.append(
                    f"[{threshold:.2f}] {text!r}: 不足{sorted(want - got)} 余分{sorted(got - want)}"
                )
            if args.show:
                print(f"{text!r}: 正解{sorted(want)} 出力{sorted(got)}")
        precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        print(
            f"閾値{threshold:.2f} 適合率{precision:.3f} 再現率{recall:.3f} F1 {f1:.3f} (tp{tp} fp{fp} fn{fn})"
        )
    if args.report:
        Path(args.report).write_text(chr(10).join(report_lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
