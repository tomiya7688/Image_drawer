"""静止画の形式（png・jpg・webp・gif・HEIC）を正規化できることを確かめる。"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from image_drawer.dataset.normalize import EXTENSIONS, load_normalized


# {
#   責務: [ _make_image: テスト用の小さな画像を指定の形式で保存する ]
#   引数: [ path: 保存先, fmt: 形式名, size: 画素数 ]
#   副作用: [ pathへ画像を書く ]
# }
def _make_image(path: Path, fmt: str, size: tuple[int, int] = (24, 16)) -> None:
    Image.new("RGB", size, (200, 40, 40)).save(path, format=fmt)


def test_supported_extensions_include_gif_and_heic():
    # 対応形式の一覧に、gifとHEIC/HEIFが含まれること。
    assert {".gif", ".heic", ".heif", ".webp", ".png", ".jpg"} <= EXTENSIONS


@pytest.mark.parametrize(
    ("name", "fmt"), [("a.png", "PNG"), ("a.jpg", "JPEG"), ("a.webp", "WEBP"), ("a.gif", "GIF")]
)
def test_still_images_load_as_rgb_with_original_size(tmp_path, name, fmt):
    # 静止画は、形式を問わずRGBで元の解像度のまま読めること。
    path = tmp_path / name
    _make_image(path, fmt)
    with load_normalized(path) as image:
        assert image.mode == "RGB"
        assert image.size == (24, 16)


def test_animated_gif_is_rejected(tmp_path):
    # 複数フレームのgifは、1枚へ黙って変換せず拒否すること。
    path = tmp_path / "anim.gif"
    frames = [Image.new("RGB", (8, 8), (255, 0, 0)), Image.new("RGB", (8, 8), (0, 0, 255))]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0)
    with pytest.raises(ValueError, match="animated"):
        load_normalized(path)


def test_heic_loads_when_pillow_heif_is_installed(tmp_path):
    # HEICは、pillow-heifがあれば読めること（無ければ確認はスキップ）。
    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    path = tmp_path / "a.heic"
    _make_image(path, "HEIF")
    with load_normalized(path) as image:
        assert image.mode == "RGB"
        assert image.size == (24, 16)
