"""複数Taggerの合算モード(重複はアンダーバーと空白を同じとみなして除く)のテスト。"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from image_drawer.prompting.core import PromptExtractionError
from image_drawer.prompting.tagging import TaggingPipeline

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


@dataclass(frozen=True)
class FakeProvider:
    provider_id: str
    model_id: str
    payload: object

    def tag(self, image: bytes, mime_type: str) -> object:
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


PIXAI = FakeProvider(
    "pixai", "pixai-v0.9", {"general": {"white_background": 0.8, "no_humans": 0.9}}
)
WD = FakeProvider("wd", "wd-large", {"general": {"white background": 0.95, "1girl": 0.6}})


def _labels(pipeline: TaggingPipeline) -> dict[str, float]:
    result = pipeline.extract(PNG, "image/png")
    return {tag.label: tag.confidence for tag in result.prepared.normalized.tags}


def test_merge_drops_underscore_space_duplicates_and_keeps_higher_confidence() -> None:
    labels = _labels(TaggingPipeline([PIXAI, WD], merge=True))
    assert sorted(label.replace("_", " ") for label in labels) == [
        "1girl",
        "no humans",
        "white background",
    ]
    white = [value for label, value in labels.items() if "white" in label]
    assert white == [0.95]  # 確信度が高い方(WD)を残す


def test_merge_skips_a_failed_tagger_but_fails_when_all_fail() -> None:
    broken = FakeProvider("bad", "bad-model", PromptExtractionError("unavailable", "down"))
    pipeline = TaggingPipeline([broken, WD], merge=True)
    assert pipeline.extract(PNG, "image/png").model_id == "wd-large"
    with pytest.raises(PromptExtractionError):
        TaggingPipeline([broken], merge=True).extract(PNG, "image/png")


def test_default_mode_still_uses_the_first_success_only() -> None:
    result = TaggingPipeline([PIXAI, WD]).extract(PNG, "image/png")
    assert result.model_id == "pixai-v0.9"
    assert TaggingPipeline([PIXAI, WD], merge=True).cache_key(PNG) != result.cache_key
