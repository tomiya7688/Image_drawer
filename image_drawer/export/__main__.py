"""python -m image_drawer.export の入口。実処理は cli.main に任せる。"""

import sys

from image_drawer.export.cli import main

if __name__ == "__main__":
    sys.exit(main())
