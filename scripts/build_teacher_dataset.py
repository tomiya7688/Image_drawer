"""共通キューなどから呼ぶための入口。実体は image_drawer.teacher.build にある。

例: python -m scripts.build_teacher_dataset --list <一覧> --out <保存先> --workers 3
"""

from image_drawer.teacher.build import main

if __name__ == "__main__":
    raise SystemExit(main())
