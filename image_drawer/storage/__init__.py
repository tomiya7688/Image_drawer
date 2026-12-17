"""容量確認（storage report）パッケージ。読み取り専用で、削除はしない。

公開するのは scan_storage（集計の辞書を返す）と main（CLIの入口）だけ。
"""

from image_drawer.storage.cli import main
from image_drawer.storage.report import scan_storage

__all__ = ["main", "scan_storage"]
