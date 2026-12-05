"""タグの有無だけが違う画像対から、タグが画像のどんな特徴を変えるかを測る分析ツール。

Datasetのタグと画像から、(1) 画像ごとの特徴(色の面積・明るさ・彩度・輪郭量・3x3の明暗)を計算し、
(2) あるタグTを持つ画像ごとに「T以外のタグが最も近い、Tを持たない画像」を対にして、特徴の差を集計する。
単純な有無の比較(unmatched)は、同時に出やすい別のタグに引きずられるため、対(matched)と並べて比べる。
ランダムに選んだ疑似タグで同じ集計をし、偶然に出る差(偽陽性)の水準も測る。

使い方:
  python scripts/tag_contrast.py features --dataset <dir> --out <npz>
  python scripts/tag_contrast.py analyze --dataset <dir> --features <npz> --out <json>
学習データは読むだけで、Gitや外部へ出さない。
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from image_drawer.training.prompt_reward import _NAMES, color_shares_of

FEATURE_NAMES = (
    *(f"share_{name}" for name in _NAMES),
    "luma",
    "saturation",
    "edge",
    *(f"grid_{row}{col}" for row in range(3) for col in range(3)),
)
SIDE = 64  # 特徴を計算する縮小サイズ


# {
#   責務: [ _image_features: 画像1枚の特徴ベクトルを計算する(白背景へ合成した縮小画像から) ]
#   処理: [ 1: 縮小、2: 12色の面積割合、3: 明るさ・彩度・輪郭量・3x3の明暗 ]
#   引数: [ path: 画像のパス ]
#   戻り値: [ vector: FEATURE_NAMESの順のfloat32配列 ]
# }
def _image_features(path: str) -> np.ndarray:
    with Image.open(path) as handle:
        rgba = handle.convert("RGBA")
        rgba.thumbnail((SIDE, SIDE), Image.BILINEAR)
    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    canvas.alpha_composite(rgba)
    rgb = np.asarray(canvas.convert("RGB"), dtype=np.float64) / 255.0
    shares = color_shares_of(rgb)
    luma = rgb @ np.array([0.299, 0.587, 0.114])
    saturation = rgb.max(axis=2) - rgb.min(axis=2)
    gradient = np.abs(np.diff(luma, axis=0))[:, :-1] + np.abs(np.diff(luma, axis=1))[:-1, :]
    rows = np.array_split(np.arange(luma.shape[0]), 3)
    cols = np.array_split(np.arange(luma.shape[1]), 3)
    grid = [luma[np.ix_(r, c)].mean() for r in rows for c in cols]
    values = [*(shares[name] for name in _NAMES), luma.mean(), saturation.mean(), gradient.mean()]
    return np.array([*values, *grid], dtype=np.float32)


# {
#   責務: [ _load_manifest: Datasetのmanifestから、画像パスとタグ(ラベルの集合)を読む ]
#   引数: [ dataset: Datasetのディレクトリ ]
#   戻り値: [ paths: 画像パスの一覧、tag_sets: 画像ごとのタグ集合 ]
# }
def _load_manifest(dataset: Path) -> tuple[list[str], list[set[str]]]:
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    paths = [str(dataset / item["image_path"]) for item in manifest["images"]]
    tag_sets = [{tag["label"] for tag in item["tags"]} for item in manifest["images"]]
    return paths, tag_sets


# {
#   責務: [ command_features: 全画像の特徴を計算してnpzへ保存する ]
#   副作用: [ --outへ書き込む ]
#   戻り値: [ code: 終了コード ]
# }
def command_features(args: argparse.Namespace) -> int:
    paths, _ = _load_manifest(Path(args.dataset))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_image_features, paths, chunksize=32))
    np.savez_compressed(args.out, features=np.stack(rows), names=np.array(FEATURE_NAMES))
    print(f"特徴を保存: {len(rows)}枚 -> {args.out}")
    return 0


# {
#   責務: [ _match: tagを持つ画像ごとに、tag以外のタグのJaccard類似度が最も高い非保有画像を選ぶ ]
#   引数: [ matrix: 画像×タグの0/1行列、column: tagの列、positives: 保有画像の添字、negatives: 非保有画像の添字、min_similarity: 対にする最低の類似度 ]
#   戻り値: [ pairs: (保有側の添字, 対の相手の添字)の配列。類似度が低い対は除く ]
# }
def _match(
    matrix: np.ndarray,
    column: int,
    positives: np.ndarray,
    negatives: np.ndarray,
    min_similarity: float,
) -> np.ndarray:
    others = np.delete(np.arange(matrix.shape[1]), column)
    pos = matrix[np.ix_(positives, others)]
    neg = matrix[np.ix_(negatives, others)]
    inter = pos @ neg.T
    union = pos.sum(axis=1)[:, None] + neg.sum(axis=1)[None, :] - inter
    similarity = inter / np.maximum(union, 1.0)
    best = similarity.argmax(axis=1)
    keep = similarity[np.arange(len(positives)), best] >= min_similarity
    return np.stack([positives[keep], negatives[best[keep]]], axis=1)


# {
#   責務: [ _effects: 対ごとの特徴差から、特徴ごとの平均差とz値を返す ]
#   戻り値: [ mean: 平均差、z: 平均差/標準誤差 ]
# }
def _effects(features: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    diff = features[pairs[:, 0]] - features[pairs[:, 1]]
    mean = diff.mean(axis=0)
    error = diff.std(axis=0, ddof=1) / np.sqrt(len(diff))
    return mean, mean / np.maximum(error, 1e-9)


# {
#   責務: [ command_analyze: 各タグについて、matchedとunmatchedの特徴差を集計し、疑似タグの偽陽性水準と並べて保存する ]
#   処理: [
#     1: 出現数が閾値以上のタグを選ぶ
#     2: タグごとに対を作り、特徴差とz値を出す(unmatchedも同じ集計)
#     3: 出現数が同程度のランダムな疑似タグで同じ集計をし、|z|>閾値の割合(偽陽性)を測る
#   ]
#   副作用: [ --outへJSONを書き込む ]
#   戻り値: [ code: 終了コード ]
# }
def command_analyze(args: argparse.Namespace) -> int:
    _, tag_sets = _load_manifest(Path(args.dataset))
    data = np.load(args.features)
    features = data["features"].astype(np.float64)
    names = [str(n) for n in data["names"]]
    count: dict[str, int] = {}
    for tags in tag_sets:
        for tag in tags:
            count[tag] = count.get(tag, 0) + 1
    total = len(tag_sets)
    vocabulary = sorted(
        (t for t, c in count.items() if args.min_count <= c <= total - args.min_count),
        key=lambda t: -count[t],
    )[: args.max_tags]
    index = {tag: i for i, tag in enumerate(vocabulary)}
    matrix = np.zeros((total, len(vocabulary)), dtype=np.float32)
    for row, tags in enumerate(tag_sets):
        for tag in tags:
            if tag in index:
                matrix[row, index[tag]] = 1.0
    rng = np.random.default_rng(args.seed)
    results: dict[str, dict[str, object]] = {}
    for tag in vocabulary:
        col = index[tag]
        has = matrix[:, col] > 0
        positives = np.flatnonzero(has)
        if len(positives) > args.max_positives:
            positives = rng.choice(positives, args.max_positives, replace=False)
        negatives = np.flatnonzero(~has)
        pairs = _match(matrix, col, positives, negatives, args.min_similarity)
        if len(pairs) < args.min_pairs:
            continue
        m_mean, m_z = _effects(features, pairs)
        u_mean = features[has].mean(axis=0) - features[~has].mean(axis=0)
        sd = features[~has].std(axis=0)
        u_z = u_mean / np.maximum(sd / np.sqrt(has.sum()), 1e-9)
        results[tag] = {
            "count": int(count[tag]),
            "pairs": int(len(pairs)),
            "matched_mean": dict(zip(names, map(float, m_mean), strict=True)),
            "matched_z": dict(zip(names, map(float, m_z), strict=True)),
            "unmatched_mean": dict(zip(names, map(float, u_mean), strict=True)),
            "unmatched_z": dict(zip(names, map(float, u_z), strict=True)),
        }
    # 疑似タグ: 実在タグと同じ出現数の、ランダムな画像集合。偶然に出る差の水準を測る
    null_hits = []
    sample = list(results)[: args.null_tags]
    for tag in sample:
        k = int(count[tag])
        fake = np.zeros((total, 1), dtype=np.float32)
        chosen = rng.choice(total, k, replace=False)
        fake[chosen, 0] = 1.0
        both = np.concatenate([matrix, fake], axis=1)
        positives = (
            chosen
            if k <= args.max_positives
            else rng.choice(chosen, args.max_positives, replace=False)
        )
        negatives = np.flatnonzero(fake[:, 0] == 0)
        pairs = _match(both, both.shape[1] - 1, positives, negatives, args.min_similarity)
        if len(pairs) >= args.min_pairs:
            _, z = _effects(features, pairs)
            null_hits.append(float((np.abs(z) > args.z).mean()))
    summary = {
        "z_threshold": args.z,
        "tags_analyzed": len(results),
        "null_false_positive_rate": float(np.mean(null_hits)) if null_hits else None,
        "matched_hit_rate": float(
            np.mean(
                [(np.abs(list(r["matched_z"].values())) > args.z).mean() for r in results.values()]
            )
        ),
        "unmatched_hit_rate": float(
            np.mean(
                [
                    (np.abs(list(r["unmatched_z"].values())) > args.z).mean()
                    for r in results.values()
                ]
            )
        ),
    }
    Path(args.out).write_text(
        json.dumps({"summary": summary, "tags": results}, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


# {
#   責務: [ main: コマンドを振り分ける ]
#   引数: [ argv: コマンドライン引数 ]
#   戻り値: [ code: 終了コード ]
# }
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("features")
    f.add_argument("--dataset", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--workers", type=int, default=4)
    a = sub.add_parser("analyze")
    a.add_argument("--dataset", required=True)
    a.add_argument("--features", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--min-count", type=int, default=60)
    a.add_argument("--max-tags", type=int, default=1500)
    a.add_argument("--max-positives", type=int, default=300)
    a.add_argument("--min-similarity", type=float, default=0.3)
    a.add_argument("--min-pairs", type=int, default=40)
    a.add_argument("--null-tags", type=int, default=150)
    a.add_argument("--z", type=float, default=4.0)
    a.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    return command_features(args) if args.command == "features" else command_analyze(args)


if __name__ == "__main__":
    sys.exit(main())
