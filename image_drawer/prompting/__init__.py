"""学習前の画像→Caption/タグ抽出、分類・整形とモデル登録。"""

from .core import (
    ExtractionAttempt,
    ExtractionResult,
    ImagePromptPipeline,
    PromptExtractionError,
    SceneDescription,
    VisionResponse,
    normalize_prompt,
    parse_scene,
)

# dataset_pipelineはimage_drawer.datasetに依存し、datasetはこのpackageに依存するため、ここでは読み込まない(循環importになる)。
# 使う側はimage_drawer.prompting.dataset_pipelineから直接importする。
from .joycaption import JoyCaptionVisionProvider
from .openai_compatible import OpenAICompatibleVisionProvider
from .prompt_composer import ComposedPrompt, PromptComposer
from .registry import (
    ImageTrainingPreprocessor,
    PreprocessorRegistry,
    TrainingPreprocessingResult,
)
from .tagger_http import HTTPTagProvider
from .text_encoder_registry import TextEncoderRegistry
from .text_condition import (
    EncodedText,
    HashedNgramTextEncoder,
    SentenceTransformerEncoder,
    TextConditionEncoder,
    TextEncodingError,
    load_text_encoder_from_settings,
)
from .vision_tagger import VisionTaggerProvider
from .tagging import (
    PreparedTags,
    ScoredTag,
    TagExtractionResult,
    TagFormatter,
    TagNormalizer,
    TagSet,
    TaggingPipeline,
)

__all__ = [
    "ComposedPrompt",
    "EncodedText",
    "ExtractionAttempt",
    "ExtractionResult",
    "HTTPTagProvider",
    "HashedNgramTextEncoder",
    "ImagePromptPipeline",
    "ImageTrainingPreprocessor",
    "JoyCaptionVisionProvider",
    "OpenAICompatibleVisionProvider",
    "PreparedTags",
    "PromptComposer",
    "PreprocessorRegistry",
    "PromptExtractionError",
    "SceneDescription",
    "ScoredTag",
    "TagExtractionResult",
    "TagFormatter",
    "TagNormalizer",
    "TagSet",
    "TextConditionEncoder",
    "TextEncoderRegistry",
    "TextEncodingError",
    "SentenceTransformerEncoder",
    "TaggingPipeline",
    "TrainingPreprocessingResult",
    "VisionResponse",
    "VisionTaggerProvider",
    "load_text_encoder_from_settings",
    "normalize_prompt",
    "parse_scene",
]
