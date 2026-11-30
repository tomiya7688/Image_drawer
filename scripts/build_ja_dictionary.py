"""日本語 -> Danbooruタグの辞書(JSON)を、tagdb-updaterの訳とWD・PixAIの語彙から作る。

入力: tagdb-updaterの dist/danbooru-general-jp.csv(MIT。タグ,日本語の2列)と、tagger語彙の selected_tags.csv。
出力: {"日本語": ["tag", ...]}。タグは語彙にあるものだけで、語彙の使用数が多い順に並べる。
補足の対応(SUPPLEMENT)は、訳表にない構造語(前髪・少女など)を手で足す。
使い方: python scripts/build_ja_dictionary.py --jp <csv> --vocab <selected_tags.csv>... --out <json>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path

# 色だけの語は、髪・目との組み立て規則で扱う(単独で *_theme などへ訳さない)
COLOR_ONLY = {
    "赤", "青", "緑", "黄", "白", "黒", "紫", "桃", "茶", "灰", "橙", "金", "銀", "紺", "青い", "赤い",
    "白い", "黒い", "ピンク", "ブラウン", "グレー", "オレンジ", "水色", "だいだい色", "アクア色",
}  # fmt: skip

# 訳表の誤訳・雑音(動詞の「着る」が dressing になるなど)。辞書に入れない
BLOCKED = {"着る", "木の下"}

# 訳表にない・曖昧な構造語の補足(日本語 -> タグ。先頭が優先)
SUPPLEMENT: dict[str, list[str]] = {
    "少女": ["1girl"], "女の子": ["1girl"], "女性": ["1girl"], "少年": ["1boy"], "男の子": ["1boy"],
    "前髪": ["bangs"], "ぱっつん": ["blunt_bangs"], "横髪": ["sidelocks"], "アホ毛": ["ahoge"],
    "ツインテール": ["twintails"], "ツインテ": ["twintails"], "ポニテ": ["ponytail"],
    "ポニーテール": ["ponytail"], "サイドテール": ["side_ponytail"], "三つ編み": ["braid"],
    "お団子": ["hair_bun"], "縦ロール": ["drill_hair"], "ショートヘア": ["short_hair"],
    "ロングヘア": ["long_hair"], "ボブ": ["bob_cut"], "姫カット": ["hime_cut"],
    "笑顔": ["smile"], "制服": ["school_uniform"], "セーラー服": ["serafuku"],
    "猫耳": ["cat_ears"], "ネコミミ": ["cat_ears"], "眼鏡": ["glasses"], "メガネ": ["glasses"],
    "犬耳": ["dog_ears"], "うさ耳": ["rabbit_ears"], "兎耳": ["rabbit_ears"], "座る": ["sitting"],
    "立っ": ["standing"], "立つ": ["standing"], "座っ": ["sitting"], "走っ": ["running"],
    "走る": ["running"], "歩い": ["walking"], "歩く": ["walking"], "寝て": ["sleeping"],
    "寝る": ["sleeping"], "飛ん": ["flying"], "飛ぶ": ["flying"], "跳ん": ["jumping"],
    "持っ": ["holding"], "持つ": ["holding"], "食べ": ["eating"], "飲ん": ["drinking"],
    "歌っ": ["singing"], "歌う": ["singing"], "踊っ": ["dancing"], "踊る": ["dancing"],
    "読ん": ["reading"], "泳い": ["swimming"], "笑っ": ["smile"], "笑う": ["smile"],
    "泣い": ["crying"], "泣く": ["crying"], "怒っ": ["angry"], "照れ": ["blush"],
    "夜空": ["night_sky"], "星空": ["starry_sky"], "夜": ["night"], "朝": ["morning"],
    "夕焼け": ["sunset"], "桜": ["cherry_blossoms"], "花": ["flower"], "海辺": ["beach"],
    "海": ["ocean"], "街": ["city"], "雨": ["rain"], "雪": ["snow"], "傘": ["umbrella"],
    "ワンピース": ["dress"], "ドレス": ["dress"], "スカート": ["skirt"], "リボン": ["ribbon"],
    "ロング": ["long_hair"], "ショート": ["short_hair"], "傘をさ": ["holding_umbrella"],
    "メイド服": ["maid"], "浴衣": ["yukata"], "花束": ["bouquet"], "眠っ": ["sleeping"],
    "眠る": ["sleeping"], "読む": ["reading"], "メイド": ["maid"], "和服": ["japanese_clothes"], "着物": ["kimono"], "水着": ["swimsuit"],
}  # fmt: skip


# {
#   責務: [ build: 訳表と語彙から、語彙内のタグだけの日本語辞書を作る ]
#   処理: [ 1: 語彙のタグ名と使用数を読む 2: 訳表のタグ(空白を_へ)が語彙にあれば、日本語(NFKC)をキーに集める 3: 使用数の多い順に並べる 4: 補足を先頭に足す ]
#   引数: [ jp_csv: タグ,日本語のCSV、vocab_csvs: selected_tags.csvの並び ]
#   戻り値: [ table: 日本語 -> タグの並び ]
# }
def build(jp_csv: Path, vocab_csvs: list[Path]) -> dict[str, list[str]]:
    counts: dict[str, int] = {}
    for path in vocab_csvs:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                counts[row["name"]] = max(counts.get(row["name"], 0), int(row.get("count") or 0))
    table: dict[str, list[str]] = {}
    with jp_csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) != 2:
                continue
            tag, ja = row[0].replace(" ", "_"), unicodedata.normalize("NFKC", row[1]).strip()
            if (
                tag in counts
                and ja
                and not tag.endswith("_theme")
                and ja not in COLOR_ONLY
                and ja not in BLOCKED
            ):
                table.setdefault(ja, []).append(tag)
    for ja, tags in table.items():
        table[ja] = sorted(set(tags), key=lambda t: -counts[t])
    for ja, tags in SUPPLEMENT.items():
        valid = [t for t in tags if t in counts]
        if valid:
            table[ja] = valid + [t for t in table.get(ja, []) if t not in valid]
    return dict(sorted(table.items()))


# {
#   責務: [ build_aliases: tagdb-updaterの4列CSV(タグ,カテゴリ,投稿数,別名)から、語彙内タグの英語の別名表を作る ]
#   引数: [ csv_path: danbooru-general.csv、vocab_csvs: selected_tags.csvの並び ]
#   戻り値: [ table: 別名 -> タグ(空白形式の別名・下線形式のタグ) ]
# }
def build_aliases(csv_path: Path, vocab_csvs: list[Path]) -> dict[str, str]:
    vocab: set[str] = set()
    for path in vocab_csvs:
        with path.open(encoding="utf-8", newline="") as handle:
            vocab |= {row["name"] for row in csv.DictReader(handle)}
    table: dict[str, str] = {}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) < 4 or not row[3].strip():
                continue
            tag = row[0].replace(" ", "_")
            if tag in vocab:
                for alias in row[3].split(","):
                    if alias.strip() and alias.strip().replace(" ", "_") not in vocab:
                        table[alias.strip()] = tag
    return dict(sorted(table.items()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jp", required=True)
    parser.add_argument("--vocab", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--aliases-csv", default="", help="danbooru-general.csv(4列)。指定すると英語の別名表も作る"
    )
    parser.add_argument("--aliases-out", default="")
    args = parser.parse_args()
    if args.aliases_csv:
        aliases = build_aliases(Path(args.aliases_csv), [Path(v) for v in args.vocab])
        Path(args.aliases_out).write_text(
            json.dumps(aliases, ensure_ascii=False, indent=0, separators=(",", ":")),
            encoding="utf-8",
        )
        print(f"英語の別名 {len(aliases)}件")
    table = build(Path(args.jp), [Path(v) for v in args.vocab])
    Path(args.out).write_text(
        json.dumps(table, ensure_ascii=False, indent=0, separators=(",", ":")), encoding="utf-8"
    )
    print(f"{len(table)}語 -> {sum(len(v) for v in table.values())}タグ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
