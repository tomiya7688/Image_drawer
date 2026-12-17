"""python -m image_drawer.storage の入口。実処理は cli.main に任せる。"""

import sys

from image_drawer.storage.cli import main

if __name__ == "__main__":
    sys.exit(main())
