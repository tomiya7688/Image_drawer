"""一括勾配(policy_gpu)がNumPy版のサンプルごとの勾配と一致することを確かめる。"""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")

from image_drawer.training.policy_gpu import batched_policy_grads  # noqa: E402

from test_policy import _samples, make_policy  # noqa: E402


# {"責務": "全head・隠れ層ありなしで、一括勾配とループ版の勾配・エントロピーが一致する", "処理": ["1: 重みをランダムな正負の倍率でループ版へ足す", "2: 一括版と全headを比較する"], "引数": ["hidden: 隠れ幅", "device: cpuまたはauto"], "戻り値": []}
@pytest.mark.parametrize("hidden", [0, 6])
@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_batched_grads_match_loop(hidden: int, device: str) -> None:
    policy = make_policy(hidden=hidden)
    # 重みを乱数にして、確率がほぼ一様な状態を避ける
    rng = np.random.default_rng(3)
    for name in policy.params:
        policy.params[name] = policy.params[name] + rng.normal(0, 0.3, policy.params[name].shape)
    samples = _samples(policy) * 3
    weights = rng.normal(size=len(samples))
    entropy_weight = 0.02
    grads = policy.new_grads()
    entropy_sum = 0.0
    for sample, weight in zip(samples, weights):
        policy.accumulate_log_prob_grad(sample, float(weight), grads)
        entropy_sum += policy.accumulate_entropy_grad(sample, entropy_weight, grads)
    arrays, entropy = batched_policy_grads(policy, samples, weights, entropy_weight, device)
    assert set(arrays) == set(grads.arrays)
    for name, expected in grads.arrays.items():
        assert np.allclose(arrays[name], expected, atol=1e-9, rtol=1e-9), name
    assert entropy == pytest.approx(entropy_sum, rel=1e-9)
