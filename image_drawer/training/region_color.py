"""領域(髪・目・服など)の色を、複数の判定を重ねて決める。

単独の方式には弱点がある。RGB最近傍は薄い色を白、影のある色を灰や茶に落とす。色相は白や黒に弱い。
ここでは (1) 知覚的に均一なLabの統計、(2) 色相ベースの判定、(3) 既存のRGB最近傍の面積割合、
(4) 外部の判定(SigLIP 2のゼロショット確率など、任意)を特徴にして、重みを学習する多クラスの
ロジスティック回帰で選ぶ。学習済みの重みはJSONで保存・読込できる(numpyだけで動く)。
"""

from __future__ import annotations

import colorsys
import json
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from image_drawer.training.prompt_reward import _NAMES, color_shares_of

HUE_BINS = 12
HUE_CLASSES = (*_NAMES,)  # 判定で返す色名の集合(prompt_rewardの12色)
_SUBSAMPLE = 4000  # 領域の画素が多いときの標本数


# {
#   責務: [ srgb_to_lab: sRGB(0〜1)をCIE Lab(D65)へ変換する ]
#   引数: [ rgb: 形状(N, 3)の0〜1のfloat ]
#   戻り値: [ lab: 形状(N, 3)の(L, a, b) ]
# }
def srgb_to_lab(rgb: NDArray[np.float64]) -> NDArray[np.float64]:
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    xyz = linear @ matrix.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack(
        [116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1
    )


def _subsample(pixels: NDArray[np.float64]) -> NDArray[np.float64]:
    return pixels[:: max(1, len(pixels) // _SUBSAMPLE)]


# {
#   責務: [ hue_name: 領域の画素の色を、色相・彩度・明度から12色のどれかに決める(色相ベースの判定) ]
#   処理: [
#     1: 中央の明るさが低ければ黒(青みの乗った黒髪も黒)
#     2: 彩度のある画素が少なければ、明るさで白・灰・黒
#     3: 彩度のある画素の色相ヒストグラムの山で、赤・橙・黄・緑・青緑・青・紫・桃へ。明るさと彩度で茶・桃・橙・黄を分ける
#   ]
#   引数: [ pixels: 形状(N, 3)の0〜1のRGB(領域の画素) ]
#   戻り値: [ name: prompt_rewardの色名 ]
# }
def hue_name(pixels: NDArray[np.float64]) -> str:
    sample = _subsample(pixels)
    hsv = np.array([colorsys.rgb_to_hsv(*p) for p in sample])
    hue, sat, val = hsv[:, 0] * 360, hsv[:, 1], hsv[:, 2]
    median_v = float(np.median(val))
    if median_v < 0.42:
        return "black"
    chroma = (sat > 0.12) & (val > 0.25)
    if chroma.mean() < 0.35:
        return "white" if median_v > 0.75 else "gray"
    hist, _ = np.histogram(hue[chroma], bins=36, range=(0, 360))
    hist = hist + np.roll(hist, 1) + np.roll(hist, -1)
    peak = int(np.argmax(hist)) * 10 + 5
    v, s = float(np.median(val[chroma])), float(np.median(sat[chroma]))
    if 295 <= peak < 345:
        return "purple" if peak < 305 or (s > 0.5 and v < 0.6) else "pink"
    if peak >= 345 or peak < 8:
        return "pink" if (s < 0.5 and v > 0.7) else "red"
    if peak < 45:
        return "brown" if v < 0.80 else ("orange" if s > 0.65 else "yellow")
    if peak < 70:
        return "yellow" if v >= 0.66 else "brown"
    if peak < 165:
        return "green"
    if peak < 200:
        return "cyan"
    if peak < 255:
        return "blue"
    return "purple"


# {
#   責務: [ region_features: 領域の画素から、判定の入力にする特徴ベクトルを作る ]
#   処理: [
#     1: Labの中央値(L, a, b)と彩度(chroma)の中央値
#     2: 彩度で重み付けした色相(Lab)のヒストグラム(HUE_BINS)
#     3: 暗い・明るい・無彩色の画素の割合
#     4: RGB最近傍の12色の面積割合
#     5: 色相ベースの判定のone-hot
#   ]
#   引数: [ pixels: 形状(N, 3)の0〜1のRGB ]
#   戻り値: [ vector: 長さFEATURE_DIMのfloat64 ]
#   エラー: [ ValueError: 画素が無い ]
# }
def region_features(pixels: NDArray[np.float64]) -> NDArray[np.float64]:
    if len(pixels) == 0:
        raise ValueError("領域の画素が空です")
    sample = _subsample(pixels)
    lab = srgb_to_lab(sample)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    angle = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
    hist, _ = np.histogram(angle, bins=HUE_BINS, range=(0, 360), weights=chroma)
    hist = hist / max(hist.sum(), 1e-9)
    shares = color_shares_of(pixels if len(pixels) <= 20000 else _subsample(pixels))
    onehot = np.zeros(len(HUE_CLASSES))
    onehot[HUE_CLASSES.index(hue_name(pixels))] = 1.0
    scalars = [
        np.median(lab[:, 0]) / 100, np.median(lab[:, 1]) / 128, np.median(lab[:, 2]) / 128,
        np.median(chroma) / 128,
        float((lab[:, 0] < 30).mean()), float((lab[:, 0] > 80).mean()), float((chroma < 8).mean()),
    ]  # fmt: skip
    return np.concatenate([scalars, hist, [shares[n] for n in _NAMES], onehot])


FEATURE_DIM = 7 + HUE_BINS + len(_NAMES) + len(HUE_CLASSES)


# {
#   責務: [
#     RegionColorEnsemble: 特徴(と任意の外部確率)から色名を選ぶ、L2正則化つきの多クラスロジスティック回帰。
#     標準化の平均・分散と重みを持ち、JSONで保存・読込できる。numpyだけで学習・推論する
#   ]
#   フィールド: [ classes: 色名の並び、mean/scale: 標準化、weights/bias: 重み ]
# }
@dataclass
class RegionColorEnsemble:
    classes: tuple[str, ...]
    mean: NDArray[np.float64]
    scale: NDArray[np.float64]
    weights: NDArray[np.float64]
    bias: NDArray[np.float64]

    # {
    #   責務: [ fit: 特徴と正解の色名から重みを学習する(クラスの出現数の逆数で重み付けし、少数の色も学ぶ) ]
    #   処理: [ 1: 標準化 2: 重み付き交差エントロピー+L2をAdamで最適化 ]
    #   引数: [ features: (N, D)、labels: 長さNの色名、l2: 正則化、steps: 反復数、seed: 初期化 ]
    #   戻り値: [ model: 学習済みのRegionColorEnsemble ]
    #   エラー: [ ValueError: 行数の不一致・空 ]
    # }
    @classmethod
    def fit(
        cls,
        features: NDArray[np.float64],
        labels: list[str],
        l2: float = 1e-2,
        steps: int = 1500,
        seed: int = 0,
    ) -> RegionColorEnsemble:
        if len(features) == 0 or len(features) != len(labels):
            raise ValueError("特徴と正解の数が合いません")
        classes = tuple(sorted(set(labels)))
        y = np.array([classes.index(label) for label in labels])
        mean = features.mean(axis=0)
        scale = np.maximum(features.std(axis=0), 1e-6)
        x = (features - mean) / scale
        counts = np.bincount(y, minlength=len(classes)).astype(np.float64)
        sample_weight = (len(y) / (len(classes) * counts))[y]
        rng = np.random.default_rng(seed)
        w = rng.normal(0, 0.01, (x.shape[1], len(classes)))
        b = np.zeros(len(classes))
        onehot = np.eye(len(classes))[y]
        m_w, v_w, m_b, v_b = np.zeros_like(w), np.zeros_like(w), np.zeros_like(b), np.zeros_like(b)
        for step in range(1, steps + 1):
            logits = x @ w + b
            logits -= logits.max(axis=1, keepdims=True)
            prob = np.exp(logits)
            prob /= prob.sum(axis=1, keepdims=True)
            delta = (prob - onehot) * sample_weight[:, None] / len(y)
            grad_w, grad_b = x.T @ delta + l2 * w, delta.sum(axis=0)
            for g, m, v, p in ((grad_w, m_w, v_w, w), (grad_b, m_b, v_b, b)):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                p -= 0.05 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        return cls(classes, mean, scale, w, b)

    # {
    #   責務: [ predict_proba: 特徴から、色名ごとの確率を返す ]
    #   引数: [ features: (N, D) または (D,) ]
    #   戻り値: [ prob: (N, クラス数)の確率 ]
    # }
    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        x = (np.atleast_2d(features) - self.mean) / self.scale
        logits = x @ self.weights + self.bias
        logits -= logits.max(axis=1, keepdims=True)
        prob = np.exp(logits)
        return prob / prob.sum(axis=1, keepdims=True)

    # {
    #   責務: [ predict: 最も確率の高い色名を返す ]
    #   引数: [ features: (N, D) または (D,) ]
    #   戻り値: [ names: 色名のリスト ]
    # }
    def predict(self, features: NDArray[np.float64]) -> list[str]:
        return [self.classes[i] for i in self.predict_proba(features).argmax(axis=1)]

    # {
    #   責務: [ to_json / from_json: 学習済みの重みを保存・読込する ]
    #   戻り値: [ text / model ]
    # }
    def to_json(self) -> str:
        return json.dumps(
            {
                "classes": list(self.classes),
                "mean": self.mean.tolist(),
                "scale": self.scale.tolist(),
                "weights": self.weights.tolist(),
                "bias": self.bias.tolist(),
            }
        )

    @classmethod
    def from_json(cls, text: str) -> RegionColorEnsemble:
        data = json.loads(text)
        return cls(
            tuple(data["classes"]),
            np.array(data["mean"]),
            np.array(data["scale"]),
            np.array(data["weights"]),
            np.array(data["bias"]),
        )
