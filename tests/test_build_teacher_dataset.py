"""教師データの保存名（キャッシュ鍵）と版の指紋を確かめる。"""

from __future__ import annotations

from pathlib import Path

from scripts.build_teacher_dataset import cache_key, painter_version

ROOT = Path(__file__).resolve().parents[1]


def test_cache_key_depends_on_image_side_and_version() -> None:
    base = cache_key(b"img", 128, "v1")
    assert base == cache_key(b"img", 128, "v1")
    assert base != cache_key(b"img2", 128, "v1")
    assert base != cache_key(b"img", 64, "v1")
    assert base != cache_key(b"img", 128, "v2")


def test_painter_version_is_stable_and_hex() -> None:
    version = painter_version(ROOT)
    assert version == painter_version(ROOT)
    assert len(version) == 16
    int(version, 16)


# {
#   責務: [ test_painter_version_changes_when_package_file_changes: 描画パッケージのどのファイルが変わっても版が変わることを確かめる ]
#   引数: [ tmp_path: 一時のリポジトリ ]
#   戻り値: [ なし ]
# }
def test_painter_version_changes_when_package_file_changes(tmp_path: Path) -> None:
    package = tmp_path / "image_drawer" / "teacher"
    package.mkdir(parents=True)
    (package / "painter.py").write_text("A = 1\n", encoding="utf-8")
    first = painter_version(tmp_path)
    (package / "painter.py").write_text("A = 2\n", encoding="utf-8")
    assert painter_version(tmp_path) != first
    (package / "other.py").write_text("B = 1\n", encoding="utf-8")
    assert painter_version(tmp_path) not in {first}


def test_safe_paint_returns_error_record_instead_of_raising(tmp_path):
    # 読めない画像は例外で全体を止めず、経路と理由を結果として返すこと。
    from scripts.build_teacher_dataset import _safe_paint

    record = _safe_paint((str(tmp_path / "missing.png"), 128, str(tmp_path), "v"))
    assert record["path"].endswith("missing.png")
    assert "error" in record
