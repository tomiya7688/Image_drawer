"""髪色などの領域の色判定を、単独の方式と重ね合わせで比べる評価ツール(交差検証つき)。

入力: element_masks.pyが保存したマスク(--save-masks)と、正解の色名(JSON: 画像パス -> タグ名)。
方式: rgb(RGB最近傍) / hue(色相ベース) / ensemble(特徴の重ね合わせ) / ensemble+siglip(外部確率も加える)。
使い方:
  python scripts/region_color_eval.py siglip --masks <dir> --truth <json> --out <npz>   # 外部確率(任意、torch必要)
  python scripts/region_color_eval.py eval --masks <dir> --truth <json> [--siglip <npz>] --element hair
学習データは読むだけで、Gitや外部へ出さない。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from image_drawer.training.region_color import RegionColorEnsemble, hue_name, region_features

TAG_TO_COLOR = {
    "blue hair": "blue", "red hair": "red", "pink hair": "pink", "blonde hair": "yellow",
    "black hair": "black", "white hair": "white", "purple hair": "purple", "brown hair": "brown",
}  # fmt: skip
SIGLIP_MODEL = "google/siglip2-base-patch16-224"
SIGLIP_COLORS = (
    "blue",
    "red",
    "pink",
    "yellow",
    "black",
    "white",
    "purple",
    "brown",
    "gray",
    "green",
    "orange",
    "cyan",
)
SIGLIP_NAMES = {"yellow": "blonde", "cyan": "light blue"}


# {
#   責務: [ _load_region: 画像と保存済みマスクから、領域の画素(0〜1のRGB)と切り抜き画像を返す ]
#   引数: [ image_path: 元画像、mask_file: element_masks.pyのnpz、element: 要素名 ]
#   戻り値: [ pixels: (N, 3)、crop: 領域外を灰色で塗った切り抜き。マスクが無ければNone ]
# }
def _load_region(image_path: str, mask_file: Path, element: str):
    if not mask_file.is_file():
        return None
    data = np.load(mask_file)
    if element not in data.files:
        return None
    width, height = (int(v) for v in data["shape"])
    mask = np.unpackbits(data[element])[: width * height].reshape(height, width).astype(bool)
    image = Image.open(image_path).convert("RGB")
    image.thumbnail((1024, 1024))
    rgb = np.asarray(image, dtype=np.float64) / 255.0
    if rgb.shape[:2] != mask.shape or not mask.any():
        return None
    ys, xs = np.where(mask)
    crop = np.where(mask[..., None], rgb, 0.5)[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    return rgb[mask], Image.fromarray((crop * 255).astype(np.uint8))


# {
#   責務: [ _samples: 正解つきの全領域を読み、(画像名, 画素, 切り抜き, 正解色)の並びにする ]
# }
def _samples(masks: Path, truth: dict[str, str], element: str):
    for path, tag in truth.items():
        stem = Path(path).stem[:60]
        region = _load_region(path, masks / f"{stem}.npz", element)
        if region is not None and tag in TAG_TO_COLOR:
            yield stem, region[0], region[1], TAG_TO_COLOR[tag]


# {
#   責務: [ command_siglip: 切り抜きにSigLIP 2のゼロショットを当て、色ごとの確率をnpzへ保存する ]
#   副作用: [ --outへ書き込む。モデルは初回に取得する ]
# }
def command_siglip(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(SIGLIP_MODEL)
    model = AutoModel.from_pretrained(SIGLIP_MODEL).to(device).eval()
    texts = [f"an anime character with {SIGLIP_NAMES.get(c, c)} hair" for c in SIGLIP_COLORS]
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
    names, probs = [], []
    for stem, _, crop, _ in _samples(Path(args.masks), truth, args.element):
        inputs = processor(
            text=texts, images=crop, padding="max_length", max_length=64, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            logits = model(**inputs).logits_per_image[0]
        probs.append(torch.softmax(logits, dim=0).cpu().numpy())
        names.append(stem)
    np.savez_compressed(
        args.out, names=np.array(names), probs=np.stack(probs), colors=np.array(SIGLIP_COLORS)
    )
    print(f"SigLIP確率を保存: {len(names)}件")
    return 0


# {
#   責務: [ command_embed: 切り抜きの画像埋め込み(SigLIP 2 Large/So400mなど)を保存する。線形プローブ用の凍結特徴 ]
#   引数: [ --model: HuggingFaceのモデルID、--out: npz ]
#   副作用: [ --outへ書き込む。モデルは初回に取得する ]
# }
def command_embed(args: argparse.Namespace) -> int:
    import torch
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.float16).to(device).eval()
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
    names, rows = [], []
    for stem, _, crop, _ in _samples(Path(args.masks), truth, args.element):
        inputs = processor(images=crop, return_tensors="pt").to(device)
        with torch.no_grad():
            vec = model.get_image_features(pixel_values=inputs["pixel_values"].half())
        vec = torch.as_tensor(getattr(vec, "pooler_output", vec)).float()
        rows.append(torch.nn.functional.normalize(vec, dim=-1)[0].cpu().numpy())
        names.append(stem)
    np.savez_compressed(args.out, names=np.array(names), probs=np.stack(rows))
    print(f"埋め込みを保存: {len(names)}件 次元{rows[0].shape[0]}")
    return 0


TAGGER_COLOR_TAGS = (
    "blue hair", "red hair", "pink hair", "blonde hair", "black hair", "white hair", "purple hair",
    "brown hair", "grey hair", "green hair", "orange hair", "aqua hair",
)  # fmt: skip


# {
#   責務: [ command_tagger: 髪の切り抜きにアプリ内のTagger(WD・PixAI)を当て、髪色タグの確率をnpzへ保存する ]
#   処理: [ 1: 切り抜きをPNGにする 2: 閾値0で全タグの確率を得る 3: 髪色タグだけを抜く(下線は空白) ]
#   副作用: [ --outへ書き込む。IMAGE_DRAWER_TAGGER_DIRのモデルを使う ]
# }
def command_tagger(args: argparse.Namespace) -> int:
    import io

    from image_drawer.prompting.local_tagger import LocalOnnxTagProvider

    providers = [
        LocalOnnxTagProvider(
            "wd", "wd-vit-large-v3", "wd-vit-large-v3", threshold=0.0, character_threshold=1.0
        ),
        LocalOnnxTagProvider(
            "pixai", "pixai-v0.9", "pixai-v0.9", threshold=0.0, character_threshold=1.0
        ),
    ]
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
    names, rows = [], []
    for stem, _, crop, _ in _samples(Path(args.masks), truth, args.element):
        buffer = io.BytesIO()
        crop.save(buffer, format="PNG")
        row: list[float] = []
        for provider in providers:
            general = provider.tag(buffer.getvalue(), "image/png")["tags"]["general"]  # type: ignore[index]
            scores = {name.replace("_", " "): value for name, value in general.items()}
            row += [scores.get(tag, 0.0) for tag in TAGGER_COLOR_TAGS]
        names.append(stem)
        rows.append(row)
    np.savez_compressed(
        args.out, names=np.array(names), probs=np.array(rows), tags=np.array(TAGGER_COLOR_TAGS)
    )
    print(f"Tagger確率を保存: {len(names)}件")
    return 0


# {
#   責務: [ command_eval: 各方式の正解率を、層化5分割の交差検証で比べる ]
#   処理: [ 1: 特徴を作る 2: rgb・hueは学習なしで判定 3: ensembleは分割ごとに学習して未学習の分割を判定 ]
# }
def command_eval(args: argparse.Namespace) -> int:
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
    rows = list(_samples(Path(args.masks), truth, args.element))
    extras: dict[str, dict[str, np.ndarray]] = {}  # 外部確率の名前 -> 画像名 -> 確率
    for label, file in (
        ("siglip", args.siglip),
        ("tagger", args.tagger),
        ("embed", args.embed),
    ):
        if file:
            data = np.load(file)
            extras[label] = dict(zip(map(str, data["names"]), data["probs"], strict=True))
    siglip = extras.get("siglip")
    labels = [row[3] for row in rows]
    base = np.array([region_features(row[1]) for row in rows])
    extra = (
        np.hstack([np.array([table[row[0]] for row in rows]) for table in extras.values()])
        if extras
        else None
    )
    siglip_only = np.array([siglip[row[0]] for row in rows]) if siglip else None
    rgb_top = [  # region_featuresのRGB最近傍の面積割合(7:7+HUE_BINS+12)のうち最大の色
        _top_rgb(base[i]) for i in range(len(rows))
    ]
    hue = [hue_name(row[1]) for row in rows]
    rng = np.random.default_rng(0)
    fold = np.zeros(len(rows), dtype=int)
    for color in set(labels):
        idx = np.flatnonzero(np.array(labels) == color)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % args.folds
    results: dict[str, list[bool]] = {"rgb": [], "hue": [], "ensemble": []}
    if extra is not None:
        results["ensemble+" + "+".join(extras)] = []
    if siglip_only is not None:
        results["siglip"] = []
    for k in range(args.folds):
        train, test = fold != k, fold == k
        stacked = "ensemble+" + "+".join(extras)
        for name, feats in (
            ("ensemble", base),
            (stacked, None if extra is None else np.hstack([base, extra])),
        ):
            if feats is None:
                continue
            model = RegionColorEnsemble.fit(
                feats[train], [labels[i] for i in np.flatnonzero(train)], l2=args.l2
            )
            predicted = model.predict(feats[test])
            results[name] += [
                p == labels[i] for p, i in zip(predicted, np.flatnonzero(test), strict=True)
            ]
        for i in np.flatnonzero(test):
            results["rgb"].append(rgb_top[i] == labels[i])
            results["hue"].append(hue[i] == labels[i])
            if siglip_only is not None:
                results["siglip"].append(SIGLIP_COLORS[int(siglip_only[i].argmax())] == labels[i])
    for name, hits in results.items():
        print(f"{name:16s} 正解率 {np.mean(hits):.3f} ({sum(hits)}/{len(hits)})")
    return 0


ADJACENT = {  # 見た目が連続していて、人でも境界が割れる色の組(許容判定に使う)
    frozenset(pair)
    for pair in (
        ("blue", "cyan"), ("red", "pink"), ("black", "gray"), ("white", "gray"),
        ("brown", "orange"), ("yellow", "orange"), ("pink", "purple"), ("blue", "purple"),
        ("yellow", "brown"), ("green", "cyan"), ("red", "orange"), ("white", "yellow"),
    )
}  # fmt: skip


# {
#   責務: [ command_audit: 交差検証の確率から、top-1・top-2・隣接色を許す正解率・色ごとのAUCと、ラベル誤りの疑い(確信学習)を出す ]
#   処理: [ 1: 重ね合わせの特徴を作る 2: 5分割で未学習の確率を得る 3: 各指標を計算 4: 自己確率が色ごとの閾値より低い画像を疑いとして保存 ]
#   副作用: [ --flagged-outへ疑いの番号(JSON)を書く ]
# }
def command_audit(args: argparse.Namespace) -> int:
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8"))
    rows = list(_samples(Path(args.masks), truth, args.element))
    extras = [np.load(f) for f in (args.siglip, args.tagger, args.embed) if f]
    tables = [dict(zip(map(str, d["names"]), d["probs"], strict=True)) for d in extras]
    labels = [row[3] for row in rows]
    feats = np.hstack(
        [np.array([region_features(row[1]) for row in rows])]
        + [np.array([t[row[0]] for row in rows]) for t in tables]
    )
    rng = np.random.default_rng(0)
    fold = np.zeros(len(rows), dtype=int)
    for color in set(labels):
        idx = np.flatnonzero(np.array(labels) == color)
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % args.folds
    classes = tuple(sorted(set(labels)))
    prob = np.zeros((len(rows), len(classes)))
    for k in range(args.folds):
        train, test = fold != k, fold == k
        model = RegionColorEnsemble.fit(
            feats[train], [labels[i] for i in np.flatnonzero(train)], l2=args.l2
        )
        assert model.classes == classes
        prob[test] = model.predict_proba(feats[test])
    y = np.array([classes.index(label) for label in labels])
    top = prob.argsort(axis=1)[:, ::-1]
    hit1 = top[:, 0] == y
    hit2 = (top[:, :2] == y[:, None]).any(axis=1)
    tolerant = hit1 | np.array(
        [frozenset((classes[top[i, 0]], classes[y[i]])) in ADJACENT for i in range(len(y))]
    )
    aucs = []
    for c in range(len(classes)):  # 色ごとの「その色か」の順位AUC
        pos, neg = prob[y == c, c], prob[y != c, c]
        aucs.append(
            float(
                (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
            )
        )
    print(f"top1 {hit1.mean():.3f}  top2 {hit2.mean():.3f}  隣接色を許す {tolerant.mean():.3f}")
    print(
        "色ごとAUC",
        {c: round(a, 3) for c, a in zip(classes, aucs, strict=True)},
        f"平均{np.mean(aucs):.3f}",
    )
    threshold = np.array([prob[y == c, c].mean() for c in range(len(classes))])
    flagged = [
        int(i)
        for i in range(len(y))
        if prob[i, y[i]] < threshold[y[i]] and not hit1[i] and prob[i].max() > 0.5
    ]
    print(
        f"ラベル誤りの疑い(確信学習): {len(flagged)}/{len(y)}  疑いを除いたtop1 {hit1[[i for i in range(len(y)) if i not in set(flagged)]].mean():.3f}"
    )
    if args.flagged_out:
        Path(args.flagged_out).write_text(json.dumps(flagged), encoding="utf-8")
    return 0


def _top_rgb(vector: np.ndarray) -> str:
    from image_drawer.training.prompt_reward import _NAMES
    from image_drawer.training.region_color import HUE_BINS

    shares = vector[7 + HUE_BINS : 7 + HUE_BINS + len(_NAMES)]
    return _NAMES[int(shares.argmax())]


# {
#   責務: [ main: コマンドを振り分ける ]
# }
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("siglip", "tagger", "embed", "eval", "audit"):
        p = sub.add_parser(name)
        p.add_argument("--masks", required=True)
        p.add_argument("--truth", required=True)
        p.add_argument("--element", default="hair")
        if name in {"siglip", "tagger", "embed"}:
            p.add_argument("--out", required=True)
            if name == "embed":
                p.add_argument("--model", default="google/siglip2-so400m-patch14-384")
        else:
            if name == "audit":
                p.add_argument("--flagged-out", default="")
            p.add_argument("--siglip", default="")
            p.add_argument("--tagger", default="")
            p.add_argument("--embed", default="")
            p.add_argument("--l2", type=float, default=1e-2)
            p.add_argument("--folds", type=int, default=5)
    args = parser.parse_args(argv)
    handlers = {
        "siglip": command_siglip,
        "tagger": command_tagger,
        "embed": command_embed,
        "eval": command_eval,
        "audit": command_audit,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
