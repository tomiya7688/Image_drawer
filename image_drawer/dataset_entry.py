"""image-drawer-dataset コマンドの入口。教師描画（teacher）と Dataset 登録（register など）を振り分ける。

dataset パッケージが teacher パッケージへ依存しないよう、2つを知る入口をここ（上位）に置く。
"""

from __future__ import annotations

import json
import sys
from typing import Sequence

from image_drawer.dataset.cli import main as dataset_main


# {
#   責務: [ main: image-drawer-dataset の入口。teacher は教師描画の入口へ、それ以外は Dataset の入口へ渡す ]
#   処理: [
#     1: 最初の引数が teacher なら image_drawer.teacher.build を実行時に読み込み、残りの引数を渡す
#     2: 読み込めなければ（numpy など未導入）理由を標準エラーへ書いて 2 を返す 3: それ以外は dataset.cli.main へ渡す
#   ]
#   引数: [ argv: コマンドライン引数（省略時は実行時の引数） ]
#   戻り値: [ exit_code: teacher は build.main の終了コード、読込失敗は 2、それ以外は dataset.cli.main の終了コード ]
# }
def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["teacher"]:
        # numpyなどは教師描画の時だけ必要なので、他のサブコマンドはこの分岐を通らず影響を受けない
        try:
            from image_drawer.teacher.build import main as teacher_main
        except ImportError as exc:
            print(
                json.dumps(
                    {
                        "error": type(exc).__name__,
                        "message": f"teacherには依存(numpyなど)が必要です: {exc}",
                    },
                    ensure_ascii=False,
                ),
                file=sys.stderr,
            )
            return 2
        return teacher_main(args[1:])
    return dataset_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
