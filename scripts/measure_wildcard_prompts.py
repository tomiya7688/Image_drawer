"""ワイルドカードから作った文章が、WDタガーの語彙のタグへ何割解決できるかを測る開発用スクリプト。"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from image_drawer.prompting.resolver_factory import build_resolver
from image_drawer.prompting.wildcard_prompts import (
    DEFAULT_TEMPLATES,
    generate_prompts,
    load_sd_resolver,
    to_tags,
)


# {
#   責務: [ main: 文章を生成し、タグへの解決率・タグ数・重複率を集計してJSONで保存する ]
#   処理: [ 1: 引数を読む 2: 文章を生成 3: タグへ解決 4: 集計を表示して保存 ]
#   引数: []
#   戻り値: []
#   副作用: [ --outへJSON Linesを書く ]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sd-root", type=Path, required=True)
    parser.add_argument("--wildcards", type=Path, required=True)
    parser.add_argument("--vocab", type=Path, required=True, help="selected_tags.csv")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    resolve = load_sd_resolver(args.sd_root, args.wildcards)
    prompts = generate_prompts(resolve, DEFAULT_TEMPLATES, args.count, args.seed)
    resolver = build_resolver([args.vocab])
    rows, tag_counts, phrase_counts, miss_counts = [], [], [], []
    for phrases in prompts:
        tags, missed = to_tags(phrases, resolver)
        rows.append({"phrases": phrases, "tags": tags})
        tag_counts.append(len(tags))
        phrase_counts.append(len(phrases))
        miss_counts.append(missed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    phrases_total, missed_total = sum(phrase_counts), sum(miss_counts)
    unique = len({tuple(sorted(r["tags"])) for r in rows})
    print(
        json.dumps(
            {
                "prompts": len(rows),
                "templates": len(DEFAULT_TEMPLATES),
                "phrases_total": phrases_total,
                "phrase_resolved_rate": round(1 - missed_total / max(phrases_total, 1), 3),
                "tags_median": statistics.median(tag_counts) if tag_counts else None,
                "tags_zero": sum(1 for n in tag_counts if n == 0),
                "unique_tag_sets": unique,
                "distinct_tags": len({t for r in rows for t in r["tags"]}),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
