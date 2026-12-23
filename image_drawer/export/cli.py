"""書き出しのCLI（python -m image_drawer.export --src <folder> --out <folder>）。

引数を読み、core.export_outputs を呼んで結果を表示する。
"""

import argparse
import json
import sys
from pathlib import Path

from image_drawer.export.core import export_outputs

# 終了コード: 成功
EXIT_OK = 0
# 終了コード: 書き出しを行えなかった（既存ファイル・元フォルダ不備など）
EXIT_FAILED = 1


# {
#   責務: [ build_parser: 書き出しCLIの引数定義を作る ]
#   処理: [ 1: --src と --out を必須にする 2: --name を繰り返し指定できるようにする 3: --settings で設定JSONを指定できるようにする ]
#   引数: [ なし ]
#   戻り値: [ parser: argparse.ArgumentParser ]
# }
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m image_drawer.export",
        description="生成物と設定を出力フォルダへ書き出します（既存ファイルは上書きしません）。",
    )
    parser.add_argument("--src", required=True, type=Path, help="画像のある元フォルダ")
    parser.add_argument("--out", required=True, type=Path, help="新しく作る出力フォルダ")
    parser.add_argument(
        "--name",
        action="append",
        default=None,
        help="書き出す画像のファイル名（繰り返し指定可。省略時は元フォルダの画像すべて）",
    )
    parser.add_argument(
        "--settings",
        type=Path,
        default=None,
        help="利用者設定のJSONファイル（秘密らしいキーは除いて書き出す）",
    )
    return parser


# {
#   責務: [ main: 引数を読み、書き出しを実行して終了コードを返す ]
#   処理: [ 1: 引数を解析する 2: --settings があればJSONとして読み、辞書であることを確かめる 3: export_outputs を呼ぶ 4: 件数を表示する ]
#   引数: [ argv: コマンドライン引数の一覧（Noneなら sys.argv を使う） ]
#   戻り値: [ code: 成功なら0、失敗なら1 ]
#   エラー: [ 書き出し不可・設定JSONの読込失敗・設定JSONがオブジェクトでない場合は理由を表示して1を返す ]
# }
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = None
    try:
        if args.settings is not None:
            with open(args.settings, encoding="utf-8") as handle:
                settings = json.load(handle)
            # 設定は辞書（JSONオブジェクト）だけを受け付ける。配列や数値では下流の処理が例外になるため、ここで理由を出して止める。
            if not isinstance(settings, dict):
                raise ValueError(
                    f"設定JSONはオブジェクト（{{...}}）である必要があります（実際の型: {type(settings).__name__}）"
                )
        names = set(args.name) if args.name else None
        manifest = export_outputs(args.src, args.out, settings=settings, names=names)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"書き出しに失敗しました: {error}", file=sys.stderr)
        return EXIT_FAILED
    print(f"書き出しました: {len(manifest['files'])} 件 -> {args.out}")
    return EXIT_OK
