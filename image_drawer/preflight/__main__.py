"""python -m image_drawer.preflight の入口。処理は cli.py に置く。"""

from __future__ import annotations

import sys

from image_drawer.preflight.cli import main

sys.exit(main())
