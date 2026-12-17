"""容量確認の表示とCLIの入口。読み取り専用で、何も削除しない。"""

import argparse
import json
import sys
from pathlib import Path

from image_drawer.storage.report import scan_storage

# 表示の単位（1024進）
_UNITS = ("B", "KB", "MB", "GB", "TB")
# 候補の表示で使う「削除していない」の一文（テストで確認する）
NOT_DELETED_NOTICE = "片付け候補（削除はしていません）"


# {
#   責務: [ _human_size: バイト数を人が読む単位の文字列にする ]
#   処理: [ 1: 1024で割って単位を上げる 2: 小数1桁で表す（Bは整数） ]
#   引数: [ size: バイト数 ]
#   戻り値: [ text: 「12.4 GB」のような文字列 ]
# }
def _human_size(size: int) -> str:
    value = float(size)
    for unit in _UNITS:
        if value < 1024 or unit == _UNITS[-1]:
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


# {
#   責務: [ format_report: scan_storage の結果を表の文字列にする ]
#   処理: [ 1: フォルダ一覧の表を作る 2: 片付け候補を理由つきで並べる 3: 候補がなければその旨を書く ]
#   引数: [ report: scan_storage の戻り値 ]
#   戻り値: [ text: 表示用の複数行の文字列 ]
# }
def format_report(report: dict) -> str:
    lines = [f"{'フォルダ':<24} {'容量':>12} {'ファイル数':>10}"]
    for folder in report["folders"]:
        lines.append(
            f"{folder['name']:<24} {_human_size(folder['bytes']):>12} {folder['files']:>10,}"
        )
    totals = report["totals"]
    lines.append(f"{'（合計）':<24} {_human_size(totals['bytes']):>12} {totals['files']:>10,}")
    lines.append("")
    lines.append(NOT_DELETED_NOTICE)
    if not report["candidates"]:
        lines.append("  （候補はありません）")
    for candidate in report["candidates"]:
        rel = Path(candidate["path"]).relative_to(report["root"])
        lines.append(f"  {rel}  {_human_size(candidate['bytes']):>12}  {candidate['reason']}")
    return "\n".join(lines)


# {
#   責務: [ main: コマンド行を読み、容量と候補を表示する ]
#   処理: [ 1: 引数を読む 2: --root が無ければ1で終わる 3: 集計して表またはJSONを出す ]
#   引数: [ argv: 引数の一覧（省略時は標準の引数） ]
#   戻り値: [ code: 終了コード（0=成功、1=フォルダが無い） ]
#   副作用: [ 標準出力へ表示する。ファイルは作成・変更・削除しない ]
#   エラー: [ --root が存在しないフォルダなら1行のエラーを標準エラーへ出して1で終わる ]
# }
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m image_drawer.storage",
        description="フォルダの容量と片付け候補を表示します（削除はしません）。",
    )
    parser.add_argument("--root", required=True, help="調べるフォルダ")
    parser.add_argument("--json", action="store_true", help="JSONで出力する")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if not root.is_dir():
        print(f"エラー: フォルダが見つかりません: {root}", file=sys.stderr)
        return 1

    report = scan_storage(root)
    if args.json:
        print(json.dumps({**report, "deleted": False}, ensure_ascii=False, indent=2))
    else:
        print(format_report(report))
    return 0
