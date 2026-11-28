"""アプリ内ONNX Taggerの、モデル未配置・設定検証のテスト(重みが無い環境でも動く)。"""

from __future__ import annotations

import pytest

from image_drawer.prompting.core import PromptExtractionError
from image_drawer.prompting.local_tagger import LocalOnnxTagProvider, model_dir_for
from image_drawer.prompting.registry import PreprocessorRegistry
from image_drawer.prompting.tagging import TaggingPipeline

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


def test_missing_weights_are_reported_as_unavailable_and_never_downloaded(tmp_path) -> None:
    provider = LocalOnnxTagProvider("wd", "wd-large", "wd-vit-large-v3", model_dir=str(tmp_path))
    with pytest.raises(PromptExtractionError) as error:
        provider.tag(PNG, "image/png")
    assert error.value.kind == "unavailable"
    with pytest.raises(PromptExtractionError):
        TaggingPipeline([provider], merge=True).extract(PNG, "image/png")


def test_unknown_family_and_thresholds_are_rejected() -> None:
    with pytest.raises(ValueError):
        LocalOnnxTagProvider("x", "m", "unknown-family")
    with pytest.raises(ValueError):
        LocalOnnxTagProvider("x", "m", "pixai-v0.9", threshold=1.5)


def test_model_dir_uses_env_then_default(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("IMAGE_DRAWER_TAGGER_DIR", str(tmp_path))
    assert model_dir_for("pixai-v0.9") == tmp_path / "pixai-v0.9"
    assert model_dir_for("pixai-v0.9", "elsewhere").as_posix() == "elsewhere"


def test_adapter_is_registered_for_settings_files() -> None:
    registry = PreprocessorRegistry()
    registry.load_settings(
        {
            "schema_version": "idraw-preprocessor-registry/v1",
            "providers": [
                {
                    "id": "wd",
                    "kind": "tagger",
                    "adapter": "local_onnx_tagger",
                    "model_id": "SmilingWolf/wd-vit-large-tagger-v3",
                    "family": "wd-vit-large-v3",
                }
            ],
            "tag_chain": ["wd"],
            "tag_merge": True,
        }
    )
    assert registry.build_tag_pipeline().merge is True


def test_device_must_be_auto_or_cpu() -> None:
    assert LocalOnnxTagProvider("x", "m", "pixai-v0.9").device == "auto"
    with pytest.raises(ValueError):
        LocalOnnxTagProvider("x", "m", "pixai-v0.9", device="tpu")
