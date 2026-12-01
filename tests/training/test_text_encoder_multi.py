"""属性辞書encoder・複数encoder連結・e5(ONNX)の契約テスト。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from image_drawer.training.text_encoder import (  # noqa: E402
    ColorKeywordTextEncoder,
    HashedNgramTextEncoder,
    get_text_encoder,
)
from image_drawer.training.text_encoder_lexicon import (  # noqa: E402
    AttributeLexiconEncoder,
    normalize_prompt,
)
from image_drawer.training.text_encoder_onnx import (  # noqa: E402
    E5_DEFAULT_DIR,
    E5_DIR_ENV,
    E5_MODEL_FILE,
    CompositeTextEncoder,
)


def test_lexicon_maps_synonyms_languages_and_tag_syntax_to_the_same_attributes() -> None:
    encoder = AttributeLexiconEncoder()
    japanese = encoder.attributes("赤い四角の画像")
    english = encoder.attributes("a red square")
    tags = encoder.attributes("(red:1.2), square")
    assert japanese == english == tags == {("color", "red"), ("shape", "square")}
    assert normalize_prompt("(Red_Hair:1.3), 1girl") == "red hair 1girl"


def test_lexicon_uses_word_boundaries_for_ascii_words() -> None:
    encoder = AttributeLexiconEncoder()
    assert ("color", "red") not in encoder.attributes("scared of heights")
    assert ("color", "red") in encoder.attributes("a Scarlet cloak")


def test_lexicon_vector_is_unit_norm_and_marks_no_attribute() -> None:
    encoder = AttributeLexiconEncoder()
    vector = encoder.encode("関係のない文章です")
    assert vector.shape == (encoder.dim,)
    assert vector[-1] == pytest.approx(1.0)
    assert float(np.linalg.norm(encoder.encode("左上の小さな黄色い円"))) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        encoder.encode("   ")


def test_lexicon_separates_colors_that_hashed_ngrams_barely_separate() -> None:
    lexicon, hashed = AttributeLexiconEncoder(), HashedNgramTextEncoder()
    red, blue = "白と赤が中心の正方形の画像", "白と青が中心の正方形の画像"
    lexicon_cos = float(lexicon.encode(red) @ lexicon.encode(blue))
    hashed_cos = float(hashed.encode(red) @ hashed.encode(blue))
    assert lexicon_cos < hashed_cos


def test_composite_concatenates_weighted_parts_to_unit_norm() -> None:
    parts = [(HashedNgramTextEncoder(), 1.0), (AttributeLexiconEncoder(), 2.0)]
    composite = CompositeTextEncoder(parts, "test")
    vector = composite.encode("赤い円")
    assert composite.dim == HashedNgramTextEncoder().dim + AttributeLexiconEncoder().dim
    assert vector.shape == (composite.dim,)
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-6)
    assert "attribute-lexicon-v1*2" in composite.encoder_version
    with pytest.raises(ValueError):
        CompositeTextEncoder([], "empty")
    with pytest.raises(ValueError):
        CompositeTextEncoder([(ColorKeywordTextEncoder(), 0.0)], "zero")


def test_registered_ids_resolve_and_missing_model_error_names_the_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert get_text_encoder("attribute-lexicon-v1").dim == AttributeLexiconEncoder.dim
    monkeypatch.setenv(E5_DIR_ENV, str(tmp_path))
    with pytest.raises(FileNotFoundError, match="huggingface.co"):
        get_text_encoder("e5-small-onnx-v1")


def _e5_available() -> bool:
    directory = Path(os.environ.get(E5_DIR_ENV) or E5_DEFAULT_DIR)
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
    except ImportError:
        return False
    return (directory / E5_MODEL_FILE).is_file()


@pytest.mark.skipif(not _e5_available(), reason="e5のONNXモデルまたはonnxruntimeが無い")
def test_e5_encoder_is_deterministic_unit_norm_and_multi_encoder_resolves() -> None:
    encoder = get_text_encoder("e5-small-onnx-v1")
    first, second = encoder.encode("赤い四角の画像"), encoder.encode("赤い四角の画像")
    assert first.shape == (384,)
    assert np.array_equal(first, second)
    assert float(np.linalg.norm(first)) == pytest.approx(1.0, abs=1e-5)
    multi = get_text_encoder("multi-e5-lexicon-v1")
    assert multi.dim == 384 + AttributeLexiconEncoder.dim + HashedNgramTextEncoder().dim
    assert float(np.linalg.norm(multi.encode("a red square"))) == pytest.approx(1.0, abs=1e-5)
