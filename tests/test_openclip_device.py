"""OpenCLIP評価のデバイス選択とOOMフォールバックを、torch無しで確認する。"""

from types import SimpleNamespace

import pytest

from image_drawer.core import StepSpec
from image_drawer.evaluation.openclip_quality import (
    LazyImages,
    OpenClipQualityEvaluator,
    build_fallback_plan,
    is_oom,
    resolve_device,
)
from image_drawer.runtime import WorkflowValidationError, resolve_parameters
from image_drawer.steps import create_mock_registry
from scripts.verify_openclip_device import compare_scores


class FakeOom(Exception):
    pass


def fake_torch(cuda_available: bool):
    cache_clears = []
    cuda = SimpleNamespace(
        is_available=lambda: cuda_available,
        OutOfMemoryError=FakeOom,
        empty_cache=lambda: cache_clears.append(1),
    )
    return SimpleNamespace(cuda=cuda, cache_clears=cache_clears)


# 重みの検証だけを通すため、空のsafetensorsファイルを作る。
@pytest.fixture
def evaluator(tmp_path):
    weights = tmp_path / "w.safetensors"
    weights.write_bytes(b"x")
    return OpenClipQualityEvaluator(str(weights), batch_size=8)


def test_auto_prefers_cuda_and_falls_back_to_cpu():
    assert resolve_device(fake_torch(True), "auto") == "cuda"
    assert resolve_device(fake_torch(False), "auto") == "cpu"


def test_explicit_device_is_respected():
    assert resolve_device(fake_torch(True), "cpu") == "cpu"
    assert resolve_device(fake_torch(False), "cuda") == "cuda"


def test_build_fallback_plan_order():
    assert build_fallback_plan("cuda", 8) == [
        ("cuda", False, 8),
        ("cuda", False, 4),
        ("cuda", False, 2),
        ("cuda", False, 1),
        ("cpu", False, 8),
    ]
    assert build_fallback_plan("cpu", 8) == [("cpu", False, 8)]


def test_is_oom_detects_type_and_message():
    torch = fake_torch(True)
    assert is_oom(torch, FakeOom())
    assert is_oom(torch, RuntimeError("CUDA out of memory"))
    assert not is_oom(torch, RuntimeError("other"))


def test_oom_walks_down_to_cpu(evaluator, monkeypatch):
    torch = fake_torch(True)
    seen = []

    def encode(_torch, _model, _tensors, _tokens, setting):
        seen.append(setting)
        if setting[0] == "cuda":
            raise FakeOom()
        return [(0.5, 0.25)]

    monkeypatch.setattr(OpenClipQualityEvaluator, "_encode", staticmethod(encode))
    similarities, execution = evaluator._run_with_fallback(torch, None, [None], None)
    assert similarities == [(0.5, 0.25)]
    assert execution == {"device": "cpu", "fp16": False, "batch_size": 8, "oom_failures": 4}
    assert seen[-1] == ("cpu", False, 8)
    assert ("cuda", False, 1) in seen
    assert not any(use_fp16 for _, use_fp16, _ in seen)
    assert len(torch.cache_clears) == 4


def test_non_oom_error_is_not_swallowed(evaluator, monkeypatch):
    def encode(*_args):
        raise ValueError("bad")

    monkeypatch.setattr(OpenClipQualityEvaluator, "_encode", staticmethod(encode))
    with pytest.raises(ValueError):
        evaluator._run_with_fallback(fake_torch(False), None, [None], None)


def test_invalid_batch_size_is_rejected(tmp_path):
    weights = tmp_path / "w.safetensors"
    weights.write_bytes(b"x")
    with pytest.raises(ValueError):
        OpenClipQualityEvaluator(str(weights), batch_size=0)


def test_rejects_bad_device_and_bool_batch(tmp_path):
    weights = tmp_path / "w.safetensors"
    weights.write_bytes(b"x")
    with pytest.raises(ValueError):
        OpenClipQualityEvaluator(str(weights), device="gpu")
    with pytest.raises(ValueError):
        OpenClipQualityEvaluator(str(weights), batch_size=True)


# 画像は使う分だけ読み込み、透明部分は白になる。
def test_images_are_loaded_per_window(tmp_path):
    image = pytest.importorskip("PIL.Image")
    paths = []
    for index in range(3):
        path = tmp_path / f"{index}.png"
        image.new("RGBA", (2, 2), (0, 0, 0, 0)).save(path)
        paths.append(str(path))
    seen = []

    def preprocess(picture):
        seen.append(picture.getpixel((0, 0)))
        return len(seen)

    images = LazyImages(paths, preprocess, workers=1)
    assert len(images) == 3 and seen == []
    assert images[0:2] == [1, 2]
    assert seen == [(255, 255, 255)] * 2


def test_workflow_rejects_non_positive_batch_size():
    registry = create_mock_registry()
    step = StepSpec(
        id="eval",
        type="EVALUATE",
        backend="openclip_quality",
        parameters={"weights_path": "w.safetensors", "batch_size": 0},
    )
    with pytest.raises(WorkflowValidationError, match="at least 1"):
        resolve_parameters(step, registry)


# 実機検証の集計は、差と順位の一致を数え、件数の違いを拒否する。
def test_compare_scores_counts_order_and_diff():
    result = compare_scores([0.0, 1.0, 2.0], [0.0, 2.0, 1.5])
    assert result["max_abs_diff"] == 1.0
    assert result["pair_order_agreement"] == pytest.approx(2 / 3)
    # 同点と大小は別の関係。ペアの向きに依らず不一致になる。
    for other in ([1.0, 0.0], [0.0, 1.0]):
        assert compare_scores([0.0, 0.0], other)["pair_order_agreement"] == 0.0
    with pytest.raises(ValueError, match="same length"):
        compare_scores([0.0], [0.0])


# 並列の読み込みは順序を保ち、透過の無い画像の画素は変えない。
def test_parallel_loading_keeps_order(tmp_path):
    image = pytest.importorskip("PIL.Image")
    paths = []
    for index in range(8):
        path = tmp_path / f"{index}.png"
        image.new("RGB", (2, 2), (index, 0, 0)).save(path)
        paths.append(str(path))
    images = LazyImages(paths, lambda picture: picture.getpixel((0, 0)), workers=4)
    assert images[0:8] == [(index, 0, 0) for index in range(8)]


# CPUでの推論はCUDAのautocastを作らない(CPU版のtorchでも動く)。
def test_cpu_encode_does_not_touch_cuda_autocast():
    torch = pytest.importorskip("torch")

    class Model:
        def to(self, _device):
            return self

        def encode_text(self, tokens):
            return tokens

        def encode_image(self, batch):
            return batch

    class NoAutocast:
        def __getattr__(self, name):
            if name == "autocast":
                raise AssertionError("autocast must not be used on CPU")
            return getattr(torch, name)

    tokens = torch.eye(2)
    images = [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])]
    result = OpenClipQualityEvaluator._encode(
        NoAutocast(), Model(), images, tokens, ("cpu", False, 1)
    )
    assert result == [(1.0, 0.0), (0.0, 1.0)]
