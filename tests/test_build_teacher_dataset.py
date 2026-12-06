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
