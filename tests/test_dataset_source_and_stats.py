"""画素統計の語・作者prompt(sidecar・A1111・ComfyUI)の読み取りと、取り込みへの反映のテスト。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from PIL import Image, PngImagePlugin  # noqa: E402

from image_drawer.dataset import DatasetManifest, create_default_registry  # noqa: E402
from image_drawer.dataset.baseline_extractors import ColorLayoutCaptionExtractor  # noqa: E402
from image_drawer.dataset.image_stats import describe_image  # noqa: E402
from image_drawer.dataset.ingest import build_prompt, register_images  # noqa: E402
from image_drawer.dataset.source_prompt import read_source_prompt  # noqa: E402


def _split_image(left: tuple[int, int, int], right: tuple[int, int, int]) -> Image.Image:
    image = Image.new("RGB", (32, 32), left)
    image.paste(right, (16, 0, 32, 32))
    return image


def test_describe_image_reports_brightness_composition_and_saturation() -> None:
    phrases = describe_image(_split_image((255, 255, 255), (0, 0, 0)))
    assert "左が明るい" in phrases and "コントラストが高い" in phrases
    flat = describe_image(Image.new("RGB", (32, 32), (200, 30, 30)))
    assert "鮮やか" in flat and "シンプル" in flat and not any("主体" in p for p in flat)
    assert describe_image(Image.new("RGB", (32, 32), (128, 128, 128)))[0] == "中間の明るさ"


def test_describe_image_locates_the_subject() -> None:
    corner = Image.new("RGB", (32, 32), (255, 255, 255))
    corner.paste((0, 0, 0), (0, 0, 8, 8))
    assert "左寄りに主体" in describe_image(corner) or "上寄りに主体" in describe_image(corner)
    centre = Image.new("RGB", (32, 32), (255, 255, 255))
    centre.paste((0, 0, 0), (10, 10, 22, 22))
    assert "中央に主体" in describe_image(centre)


def test_caption_includes_phrases_and_prompt_does_not_repeat_them() -> None:
    image = _split_image((255, 255, 255), (220, 40, 40))
    caption = ColorLayoutCaptionExtractor().extract(image)
    assert caption.startswith("白と赤が中心の")
    tags = [{"label": "白", "confidence": 0.5}, {"label": "桃", "confidence": 0.1}]
    assert build_prompt(caption, tags) == f"{caption}（桃）"


def test_sidecar_text_is_read_and_limited(tmp_path: Path) -> None:
    image = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(image)
    assert read_source_prompt(image) is None
    (tmp_path / "a.txt").write_text("1girl,  red   hair\n", encoding="utf-8")
    source = read_source_prompt(image)
    assert source is not None and source.text == "1girl, red hair" and source.origin == "sidecar"
    (tmp_path / "a.txt").write_text("x" * 100_000, encoding="utf-8")
    assert read_source_prompt(image) is None  # 大きすぎる sidecar は読まない


def test_a1111_parameters_keep_only_the_prompt(tmp_path: Path) -> None:
    info = PngImagePlugin.PngInfo()
    info.add_text(
        "parameters",
        "a red square, simple\nNegative prompt: blurry\nSteps: 20, Seed: 123, Model: secret",
    )
    path = tmp_path / "b.png"
    Image.new("RGB", (8, 8)).save(path, pnginfo=info)
    source = read_source_prompt(path)
    assert source is not None and source.origin == "a1111"
    assert source.text == "a red square, simple"
    assert "Seed" not in source.text and "secret" not in source.text


def test_comfyui_prompt_prefers_the_sampler_positive_input(tmp_path: Path) -> None:
    graph = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "ugly, blurry"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a blue circle"}},
        "3": {
            "class_type": "KSampler",
            "inputs": {"positive": ["2", 0], "negative": ["1", 0], "seed": 99},
        },
    }
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", json.dumps(graph))
    path = tmp_path / "c.png"
    Image.new("RGB", (8, 8)).save(path, pnginfo=info)
    source = read_source_prompt(path)
    assert source is not None and source.origin == "comfyui" and source.text == "a blue circle"


def test_register_images_puts_the_author_prompt_first_and_keeps_it_on_rerun(
    tmp_path: Path,
) -> None:
    source_dir, dataset = tmp_path / "src", tmp_path / "ds"
    source_dir.mkdir()
    Image.new("RGB", (32, 32), (220, 40, 40)).save(source_dir / "x.png")
    (source_dir / "x.txt").write_text("a red square", encoding="utf-8")
    registry = create_default_registry()
    for _ in range(2):  # 2回目は再登録しても作者promptが残る
        register_images(
            source_dir,
            dataset,
            registry,
            tagger_id="color-layout-tags",
            captioner_id="color-layout-caption",
        )
        (image,) = DatasetManifest.load(dataset).images
        assert image.source_prompt == "a red square" and image.source_origin == "sidecar"
        assert image.training_prompt.startswith("a red square。")
        assert "赤が中心" in image.training_prompt
        (source_dir / "x.txt").unlink(missing_ok=True)
