"""導入前の環境確認のCLI本体。python -m image_drawer.preflight から呼ばれる。

- 1項目1行で OK・NG・未確認を表示し、NG には直し方を付ける。
- 必須項目がすべて OK なら終了コード 0、1つでも必須が NG なら 1。
- 外部通信・モデル読込はしない。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Sequence

from image_drawer.preflight.checks import STATUS_NG, STATUS_OK, CheckRecord, run_checks

EXIT_OK = 0
EXIT_REQUIRED_NG = 1


# {
#   責務: [ format_line: 1項目を人が読む1行の表示にする ]
#   処理: [
#     1: 状態に応じて [OK]・[NG]・[未確認] の見出しを付ける
#     2: NG のときは必須・任意の区別と直し方を付ける
#   ]
#   引数: [ record: 1項目の確認結果 ]
#   戻り値: [ 表示用の1行の文字列 ]
# }
def format_line(record: CheckRecord) -> str:
    if record.status == STATUS_OK:
        return f"[OK]   {record.name} {record.detail}"
    if record.status == STATUS_NG:
        tag = "必須" if record.required else "任意"
        line = f"[NG]   {record.name} {record.detail}（{tag}）"
        return f"{line} → {record.fix}" if record.fix else line
    return f"[{record.status}] {record.name} {record.detail}"


# {
#   責務: [ exit_code: 必須項目の結果から終了コードを決める ]
#   処理: [ 1: 必須項目のうち OK 以外が1つでもあれば 1 にする 2: それ以外は 0 にする ]
#   引数: [ records: 確認結果の列 ]
#   戻り値: [ 0（必須がすべて OK）または 1 ]
# }
def exit_code(records: Sequence[CheckRecord]) -> int:
    for record in records:
        if record.required and record.status != STATUS_OK:
            return EXIT_REQUIRED_NG
    return EXIT_OK


# {
#   責務: [ main: 引数を読んで確認を実行し、結果を表示して終了コードを返す ]
#   処理: [
#     1: --model-dir・--image-dir・--json を解析する
#     2: checker で確認を実行する
#     3: --json なら JSON 配列、そうでなければ1項目1行で表示する（flush する）
#     4: 必須の結果から終了コードを決める
#   ]
#   引数: [
#     argv: コマンドライン引数（None なら sys.argv[1:]）
#     checker: model_dir・image_dir を受けて確認結果の列を返す関数（テストで差し替える）
#   ]
#   戻り値: [ 終了コード（0 または 1） ]
# }
def main(
    argv: Sequence[str] | None = None,
    *,
    checker: Callable[[Path | None, Path | None], list[CheckRecord]] | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m image_drawer.preflight",
        description="学習・描画の前に、部品・GPU・モデル・画像フォルダを確かめます。",
    )
    parser.add_argument(
        "--model-dir", type=Path, default=None, help="モデルフォルダ（指定時だけ確認）"
    )
    parser.add_argument(
        "--image-dir", type=Path, default=None, help="画像フォルダ（指定時だけ確認）"
    )
    parser.add_argument("--json", action="store_true", help="結果を JSON 配列で出す")
    args = parser.parse_args(argv)

    run = checker if checker is not None else (lambda model, image: run_checks(model, image))
    records = run(args.model_dir, args.image_dir)

    if args.json:
        print(json.dumps([r.to_dict() for r in records], ensure_ascii=False, indent=2), flush=True)
    else:
        for record in records:
            print(format_line(record), flush=True)
    return exit_code(records)
