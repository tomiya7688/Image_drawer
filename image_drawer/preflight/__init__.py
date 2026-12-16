"""導入前の環境確認（preflight）のパッケージ。

- run_checks: 確認項目を実行して結果の一覧を返す（checks.py）
- main: CLI の本体。終了コードを返す（cli.py）
"""

from __future__ import annotations

from image_drawer.preflight.cli import main
from image_drawer.preflight.checks import run_checks

__all__ = ["main", "run_checks"]
