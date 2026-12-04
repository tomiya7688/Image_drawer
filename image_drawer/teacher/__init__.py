"""画像から、固定制作工程に沿った自作の描き順(Action列)を作る教師描画器。人のデータは使わない。"""

from .painter import StageReport, TeacherPainter, TeacherResult

__all__ = ["StageReport", "TeacherPainter", "TeacherResult"]
