"""OpenCLIP評価のデバイス選択とOOMフォールバックを、torch無しで確認する。"""

from types import SimpleNamespace

import pytest

from image_drawer.evaluation.openclip_quality import (
    OpenClipQualityEvaluator,
    fallback_plan,
    is_oom,
    resolve_device,
)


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


def test_fallback_plan_order():
    assert fallback_plan("cuda", 8) == [
        ("cuda", True, 8),
        ("cuda", True, 4),
        ("cuda", True, 2),
        ("cuda", True, 1),
        ("cuda", False, 1),
        ("cpu", False, 8),
    ]
    assert fallback_plan("cpu", 8) == [("cpu", False, 8)]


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
    assert evaluator._run_with_fallback(torch, None, [None], None) == [(0.5, 0.25)]
    assert seen[-1] == ("cpu", False, 8)
    assert ("cuda", False, 1) in seen
    assert len(torch.cache_clears) == 5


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
    import pytest

    weights = tmp_path / "w.safetensors"
    weights.write_bytes(b"x")
    with pytest.raises(ValueError):
        OpenClipQualityEvaluator(str(weights), device="gpu")
    with pytest.raises(ValueError):
        OpenClipQualityEvaluator(str(weights), batch_size=True)
