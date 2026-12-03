"""方策勾配の一括計算(PyTorch)。サンプルごとのPythonループをhead単位の行列演算にまとめ、GPUで動かす。

NumPy版(policy.pyのaccumulate_*_grad)と同じ数式をfloat64で計算し、結果は数値誤差の範囲で一致する。
torchが無い・CUDAが使えないときは呼び出し側がNumPy版へ戻す(torchが無ければ ImportError)。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch  # 未導入ならこのmoduleのimportがImportErrorになり、呼び出し側がNumPy版へ戻る
from numpy.typing import NDArray

from image_drawer.training.policy import TRUNK, ParametricPolicy, PolicySample, categorical_terms


# {
#   責務: [ resolve_device: 'auto'/'cuda'/'cpu'から実際に使うtorchデバイス名を決める ]
#   処理: [ autoはCUDAが使えればcuda、無ければcpu。cudaを明示してCUDAが無ければ例外 ]
#   引数: [ requested: 'auto' | 'cuda' | 'cpu' ]
#   戻り値: [ name: 'cuda' または 'cpu' ]
#   エラー: [ ImportError: torch未導入, RuntimeError: cuda指定でCUDAが使えない, ValueError: 未知の値 ]
# }
def resolve_device(requested: str) -> str:

    if requested not in ("auto", "cuda", "cpu"):
        raise ValueError(f"deviceはauto/cuda/cpuのどれかです: {requested}")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDAが使えません")
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


# {
#   責務: [ batched_policy_grads: 全サンプルのlog pi勾配とエントロピー勾配をhead単位でまとめて計算する ]
#   処理: [
#     1: 特徴行列と隠れ層(tanh)を一括計算
#     2: 各サンプルが選んだカテゴリ(categorical_terms)をhead名ごとに集める
#     3: headごとにマスク付きsoftmax、(onehot-p)/T と エントロピー項から出力側勾配gを作る
#     4: grads[head] = g^T @ 入力、隠れ層があれば trunk へ逆伝播
#   ]
#   引数: [ policy: ParametricPolicy, samples: サンプル列, weights: サンプルごとのlog pi勾配の重み, entropy_weight: エントロピー勾配の重み(共通), device: 'auto'/'cuda'/'cpu' ]
#   戻り値: [ (arrays: head名->勾配(NumPy float64), entropy_total: 全カテゴリのエントロピー合計) ]
#   補足: [ 数式はpolicy.pyのaccumulate_log_prob_grad/accumulate_entropy_gradと同一 ]
# }
def batched_policy_grads(
    policy: ParametricPolicy,
    samples: Sequence[PolicySample],
    weights: Sequence[float],
    entropy_weight: float,
    device: str = "auto",
) -> tuple[dict[str, NDArray[np.float64]], float]:

    dev = torch.device(resolve_device(device))
    f64 = torch.float64
    temperature = policy.config.softmax_temperature
    feature_matrix = torch.as_tensor(np.stack([s.features for s in samples]), dtype=f64, device=dev)
    if policy.hidden:
        trunk = torch.as_tensor(policy.params[TRUNK], dtype=f64, device=dev)
        hidden = torch.tanh(feature_matrix @ trunk.T)
        inputs = torch.cat([feature_matrix, hidden], dim=1)
    else:
        hidden = None
        inputs = feature_matrix

    # head名 -> (サンプル番号, 選んだ添字, マスク)の並び
    groups: dict[str, tuple[list[int], list[int], list[NDArray[np.bool_] | None]]] = {}
    for number, sample in enumerate(samples):
        size_mask = policy._size_mask(sample.stage_id)
        for name, index, mask in categorical_terms(sample, policy.config.stroke_shape, size_mask):
            rows, picks, masks = groups.setdefault(name, ([], [], []))
            rows.append(number)
            picks.append(index)
            masks.append(mask)

    weight_vector = torch.as_tensor(np.asarray(weights, dtype=np.float64), dtype=f64, device=dev)
    arrays: dict[str, torch.Tensor] = {
        name: torch.zeros_like(torch.as_tensor(value, dtype=f64, device=dev))
        for name, value in policy.params.items()
    }
    entropy_total = torch.zeros((), dtype=f64, device=dev)
    for name, (rows, picks, masks) in groups.items():
        weight_matrix = torch.as_tensor(policy.params[name], dtype=f64, device=dev)
        row_index = torch.as_tensor(rows, dtype=torch.long, device=dev)
        x = inputs[row_index]
        size = weight_matrix.shape[0]
        mask_matrix = torch.as_tensor(
            np.stack([np.ones(size, dtype=bool) if m is None else m for m in masks]), device=dev
        )
        logits = (x @ weight_matrix.T) / temperature
        logits = logits.masked_fill(~mask_matrix, float("-inf"))
        probabilities = torch.softmax(logits, dim=1)
        pick_onehot = torch.zeros_like(probabilities)
        pick_onehot[torch.arange(len(rows), device=dev), torch.as_tensor(picks, device=dev)] = 1.0
        positive = probabilities > 0
        safe = torch.where(positive, probabilities, torch.ones_like(probabilities))
        log_safe = torch.log(safe)
        entropy = -(probabilities * log_safe).sum(dim=1, keepdim=True)
        entropy_total = entropy_total + entropy.sum()
        w = weight_vector[row_index].unsqueeze(1)
        output_grad = (
            w * (pick_onehot - probabilities)
            - entropy_weight * probabilities * (log_safe + entropy)
        ) / temperature
        arrays[name] = arrays[name] + output_grad.T @ x
        if hidden is not None:
            fd = feature_matrix.shape[1]
            back = output_grad @ weight_matrix[:, fd:]
            hidden_rows = hidden[row_index]
            arrays[TRUNK] = (
                arrays[TRUNK]
                + (back * (1.0 - hidden_rows * hidden_rows)).T @ (feature_matrix[row_index])
            )
    return {n: a.cpu().numpy() for n, a in arrays.items()}, float(entropy_total.item())
