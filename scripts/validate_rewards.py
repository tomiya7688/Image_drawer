"""報酬の候補を、学習に使う前に実画像で検定する。

問い: その報酬は「自分の文章に合う絵」を「他の画像の文章」より高く採点できるか。解像度と描き方ごとに測る。
文章はPixAI taggerのタグで作り、採点は別のモデル(WD tagger・SigLIP2)と現行の画素報酬で行う。
学習はしない。画像・タグは出力へ保存せず、集計値だけを書く。
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from image_drawer.prompting.local_tagger import _load, _prepare, model_dir_for
from image_drawer.teacher import TeacherPainter
from image_drawer.training.reward import RewardEvaluator, TargetFeatures
from image_drawer.training.config import RewardConfig

PIXEL_SIDE = 32  # 現行の学習の報酬の解像度
PROMPT_TAGS = 20  # SigLIP2の文章長(64トークン)に収まる数
PROMPT_THRESHOLD = 0.35
HARD_NEGATIVES = 10  # 似た文章との比較に使う件数
SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


# {
#   責務: [ pairwise_accuracy: 候補画像iが自分の文章iを、文章の違う他の画像jより高く採点する割合を測る ]
#   処理: [ 1: 行iごとに s[i,i] > s[i,j] の割合(同点は0.5) 2: 画像を単位にブートストラップして95%区間を出す 3: 1位になる割合も数える ]
#   引数: [ scores: (N,N)の点。行=候補画像、列=文章, prompts: 長さNの文章(同じ文章の組は比較しない), seed: ブートストラップの乱数種, negatives: 画像ごとに比べる他の文章の番号。省略時は全て ]
#   戻り値: [ result: accuracy(偶然は0.5), ci_low, ci_high, top1(偶然は約1/N), n ]
# }
def pairwise_accuracy(
    scores: NDArray[np.float64], prompts: list, seed: int = 0, negatives: list | None = None
) -> dict:
    rows, top = [], []
    for i in range(len(prompts)):
        pool = range(len(prompts)) if negatives is None else negatives[i]
        others = [j for j in pool if prompts[j] != prompts[i]]
        if not others:
            continue
        own, rest = scores[i, i], scores[i, others]
        rows.append(float((own > rest).mean() + 0.5 * (own == rest).mean()))
        top.append(float(own > rest.max()))
    values = np.asarray(rows)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), size=(2000, len(values)))].mean(axis=1)
    return {
        "accuracy": float(values.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "top1": float(np.mean(top)),
        "n": len(values),
    }


# {
#   責務: [ hard_negatives: 画像ごとに、タグの重なりが大きい他の画像(似た文章)を選ぶ ]
#   処理: [ 1: タグ集合のJaccard係数を求める 2: 文章が同じ画像と自分を除き、大きい順にk件取る(同点は番号順) ]
#   引数: [ tag_sets: 画像ごとのタグ番号の並び, k: 件数 ]
#   戻り値: [ negatives: 画像ごとの番号の並び ]
# }
def hard_negatives(tag_sets: list, k: int = HARD_NEGATIVES) -> list:
    sets = [set(tags) for tags in tag_sets]
    out = []
    for i, own in enumerate(sets):
        overlap = [
            (-len(own & other) / len(own | other), j)
            for j, other in enumerate(sets)
            if j != i and other != own
        ]
        out.append([j for _, j in sorted(overlap)[:k]])
    return out


# {
#   責務: [ measure: 点の行列から、全ての他の文章との比較と、似た文章だけとの比較をまとめて返す ]
#   引数: [ scores: (N,N)の点, prompts: 文章, negatives: hard_negativesの結果 ]
#   戻り値: [ result: pairwise_accuracyの値に、hard(似た文章との比較)を加えたもの ]
# }
def measure(scores: NDArray[np.float64], prompts: list, negatives: list) -> dict:
    result = pairwise_accuracy(scores, prompts)
    result["hard"] = pairwise_accuracy(scores, prompts, negatives=negatives)
    return result


# {
#   責務: [ contrast_scores: タグ確率の行列から、文章ごとの「他の候補画像より、そのタグがどれだけ出ているか」を点にする ]
#   処理: [ 1: 確率をlogitにする 2: タグごとに候補画像の平均を引く(どの絵にも出るタグの影響を除く) 3: 文章のタグで平均する ]
#   引数: [ probabilities: (N,T)の確率, tag_sets: 文章ごとのタグ番号の並び ]
#   戻り値: [ scores: (N,N) ]
# }
def contrast_scores(probabilities: NDArray, tag_sets: list) -> NDArray[np.float64]:
    clipped = np.clip(probabilities.astype(np.float64), 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped))
    logits -= logits.mean(axis=0, keepdims=True)
    return np.stack([logits[:, tags].mean(axis=1) for tags in tag_sets], axis=1)


# {"責務": "ONNX taggerの全タグの確率を返す(閾値で切らない)", "フィールド": {"model": "読み込んだtagger", "providers": "ONNX Runtimeの実行先", "general": "一般タグの番号", "names": "全タグ名"}}
class _Tagger:
    def __init__(self, family: str) -> None:
        self.model = _load(family, model_dir_for(family), "auto")
        self.providers = self.model.session.get_providers()
        self.general = [i for i, (_, category) in enumerate(self.model.tags) if category == 0]
        self.names = [name for name, _ in self.model.tags]

    # {"責務": "画像1枚の全タグの確率を返す", "処理": "PNGにして前処理しONNXを実行", "引数": "image: PIL画像", "戻り値": "確率の配列"}
    def scores(self, image: Image.Image) -> NDArray[np.float32]:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        array = _prepare(self.model, buffer.getvalue())
        output = self.model.session.run([self.model.output_name], {self.model.input_name: array})
        return output[0][0]


# {"責務": "SigLIP2の画像と文章の単位埋め込みを、GPUがあればGPUで作る", "フィールド": {"torch": "遅延importしたtorch", "device": "cudaかcpu", "model": "SigLIP2", "processor": "前処理器"}}
class _SigLip:
    def __init__(self, model_dir: str) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(model_dir).eval().to(self.device)
        self.processor = AutoProcessor.from_pretrained(model_dir)

    # {"責務": "出力から埋め込みを取り出して単位長にする", "処理": "pooler_outputを優先してL2正規化", "引数": "output: テンソルまたはpooler_outputを持つ出力", "戻り値": "NumPy行列"}
    def _unit(self, output):
        tensor = output.pooler_output if hasattr(output, "pooler_output") else output
        return self.torch.nn.functional.normalize(tensor, dim=-1).cpu().numpy()

    # {"責務": "画像の列の埋め込みを返す", "処理": "16枚ずつ推論して連結", "引数": "images: PIL画像の列", "戻り値": "(N,D)"}
    def images(self, images: list) -> NDArray:
        out = []
        for start in range(0, len(images), 16):
            batch = self.processor(images=images[start : start + 16], return_tensors="pt")
            with self.torch.no_grad():
                out.append(self._unit(self.model.get_image_features(**batch.to(self.device))))
        return np.concatenate(out)

    # {"責務": "文章の列の埋め込みを返す", "処理": "64トークンへ揃えて推論", "引数": "texts: 文章の列", "戻り値": "(N,D)"}
    def texts(self, texts: list) -> NDArray:
        batch = self.processor(
            text=texts, padding="max_length", truncation=True, max_length=64, return_tensors="pt"
        )
        with self.torch.no_grad():
            return self._unit(self.model.get_text_features(**batch.to(self.device)))


# {"責務": "透明部を白へ合成してRGBにする", "処理": "白地へalpha合成", "引数": "path: 画像のパス", "戻り値": "RGB画像"}
def load_rgb(path: Path) -> Image.Image:
    rgba = Image.open(path).convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    canvas.alpha_composite(rgba)
    return canvas.convert("RGB")


# {
#   責務: [ build_candidates: 画像1枚から、検定する候補画像(原寸相当・縮小・教師の描画・白紙)を作る ]
#   処理: [ 1: 448pxの原画と白紙を作る 2: 指定の一辺へ平均で縮めて448pxへ拡大する 3: 指定があれば教師描画器で描く ]
#   引数: [ image: 原画像, sizes: 縮小する一辺, teacher_side: 教師描画の一辺(0なら作らない) ]
#   戻り値: [ candidates: 候補名->PIL画像。縮小したものは448pxへ拡大して採点器へ渡す ]
# }
def build_candidates(image: Image.Image, sizes: list, teacher_side: int) -> dict:
    square = image.resize((448, 448), Image.Resampling.BICUBIC)
    out = {"original": square, "blank": Image.new("RGB", (448, 448), (255, 255, 255))}
    for side in sizes:
        small = image.resize((side, side), Image.Resampling.BOX)
        out[f"downscale{side}"] = small.resize((448, 448), Image.Resampling.BICUBIC)
    if teacher_side:
        painted = TeacherPainter(teacher_side).paint(image).image
        out[f"teacher{teacher_side}"] = Image.fromarray(painted).resize(
            (448, 448), Image.Resampling.BICUBIC
        )
    return out


# {"責務": "現行の画素報酬(final_quality)用の特徴を作る", "処理": "平均で縮小し0〜1にする", "引数": "image: 画像", "戻り値": "TargetFeatures"}
def pixel_features(image: Image.Image) -> TargetFeatures:
    small = image.resize((PIXEL_SIDE, PIXEL_SIDE), Image.Resampling.BOX)
    return TargetFeatures("x", PIXEL_SIDE, np.asarray(small, dtype=np.float64) / 255.0)


# {
#   責務: [ prepare_samples: 実画像を抽出し、文章(タグ)・採点用のタグ番号・候補画像を作る ]
#   処理: [ 1: 画像を乱数順にする 2: 文章用taggerで採点側にもあるタグを選び、3個未満は飛ばす 3: 候補画像をargs.workers個のプロセスで作る(教師描画がCPU1コアで重いため)。順序は抽出順を保つ ]
#   引数: [ args: コマンド引数, prompt_model: 文章用tagger, judge: 採点用tagger ]
#   戻り値: [ samples: prompts, tag_sets, candidates, seconds(段階ごとの所要秒) ]
# }
def prepare_samples(args: argparse.Namespace, prompt_model: _Tagger, judge: _Tagger) -> dict:
    files = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in SUFFIXES)
    random.Random(args.seed).shuffle(files)
    judge_index = {name: i for i, name in enumerate(judge.names)}
    prompts, tag_sets, pending, candidates = [], [], [], []
    seconds = {"prompt": 0.0, "candidates": 0.0}
    started = time.time()
    pool = ProcessPoolExecutor(max_workers=args.workers)
    for path in files:
        if len(pending) == args.n:
            break
        try:
            image = load_rgb(path)
        except (OSError, ValueError):
            continue
        mark = time.time()
        probability = prompt_model.scores(image)
        seconds["prompt"] += time.time() - mark
        ranked = sorted(prompt_model.general, key=lambda i: -probability[i])
        names = [
            prompt_model.names[i]
            for i in ranked
            if probability[i] >= PROMPT_THRESHOLD and prompt_model.names[i] in judge_index
        ][:PROMPT_TAGS]
        if len(names) < 3:
            continue
        pending.append(pool.submit(build_candidates, image, args.sizes, args.teacher_side))
        prompts.append(", ".join(n.replace("_", " ") for n in names))
        tag_sets.append([judge_index[n] for n in names])
    mark = time.time()  # ここからは候補画像の完成を待つ時間
    with pool:
        for future in pending:
            candidates.append(future.result())
            if len(candidates) % 10 == 0 or len(candidates) == len(pending):
                print(
                    f"prepared {len(candidates)}/{args.n} {time.time() - started:.0f}s", flush=True
                )
    seconds["candidates"] = time.time() - mark
    return {"prompts": prompts, "tag_sets": tag_sets, "candidates": candidates, "seconds": seconds}


# {
#   責務: [ cached_samples: 準備済みの試料があれば再利用し、無ければ作って保存する ]
#   引数: [ args: コマンド引数(cacheが空なら保存しない), prompt_model: 文章用tagger, judge: 採点用tagger ]
#   戻り値: [ samples: prepare_samplesの戻り値 ]
#   副作用: [ --cacheへpickleを書く。画像と文章を含むためローカルに置き、共有しない ]
#   エラー: [ 抽出条件の違うキャッシュはValueError ]
#   補足: [ pickleは自分で書いたファイルだけを指定する ]
# }
def cached_samples(args: argparse.Namespace, prompt_model: _Tagger, judge: _Tagger) -> dict:
    # 抽出条件か文章の作り方が変わったら、保存した試料は使わない
    key = [str(args.images), args.n, args.seed, list(args.sizes), args.teacher_side]
    key += ["pixai-v0.9", "wd-vit-large-v3", PROMPT_TAGS, PROMPT_THRESHOLD]
    if args.cache and args.cache.exists():
        stored = pickle.loads(args.cache.read_bytes())
        if stored["key"] != key:
            raise ValueError(f"cache was built with other settings: {args.cache}")
        print(f"reuse prepared samples: {args.cache}", flush=True)
        return stored["samples"]
    samples = prepare_samples(args, prompt_model, judge)
    if args.cache:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        args.cache.write_bytes(pickle.dumps({"key": key, "samples": samples}))
    return samples


# {
#   責務: [ main: 実画像を抽出し、候補画像ごとに各報酬の文章識別の正確さを測ってJSONと表を出す ]
#   処理: [ 1: 全モデルを読み込み、試し入力を通して早く失敗させる 2: 試料を用意する 3: 候補ごとに採点して集計する ]
#   引数: [ argv: コマンド引数 ]
#   戻り値: [ code: 終了コード ]
#   副作用: [ --outへ集計値を書く。--cache指定時は試料、--matrices指定時は点の行列を保存する ]
# }
def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizes", type=int, nargs="*", default=[32, 64, 128, 256])
    ap.add_argument("--teacher-side", type=int, default=128)
    ap.add_argument("--siglip-dir", default="")
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--workers", type=int, default=3, help="候補画像を作るプロセス数")
    ap.add_argument("--matrices", type=Path, help="点の行列(.npz)の保存先。Git管理外に置く")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    started = time.time()

    prompt_model, judge = _Tagger("pixai-v0.9"), _Tagger("wd-vit-large-v3")
    siglip = _SigLip(args.siglip_dir) if args.siglip_dir else None
    probe = Image.new("RGB", (448, 448), (255, 255, 255))
    prompt_model.scores(probe)
    judge.scores(probe)
    if siglip:
        siglip.images([probe])
        siglip.texts(["probe"])
    print(f"models ready {time.time() - started:.0f}s {judge.providers[0]}", flush=True)

    samples = cached_samples(args, prompt_model, judge)
    prompts, tag_sets = samples["prompts"], samples["tag_sets"]
    candidates = samples["candidates"]
    text_embeddings = siglip.texts(prompts) if siglip else None
    evaluator = RewardEvaluator(RewardConfig(), PIXEL_SIDE)
    targets = [pixel_features(c["original"]) for c in candidates]

    negatives = hard_negatives(tag_sets)
    results: dict = {}
    matrices: dict = {}
    for kind in candidates[0]:
        images = [c[kind] for c in candidates]
        entry = {}
        probabilities = np.stack([judge.scores(image) for image in images])
        scored = {"wd_tag": contrast_scores(probabilities, tag_sets)}
        if siglip:
            logits = siglip.images(images) @ text_embeddings.T
            logits -= logits.mean(axis=0, keepdims=True)  # どの絵にも合う文章の偏りを除く
            scored["siglip2"] = logits.astype(np.float64)
        pixels = [pixel_features(image).rgb for image in images]
        matrix = np.array([[evaluator.final_quality(rgb, t) for t in targets] for rgb in pixels])
        scored["pixel32_needs_target"] = matrix
        for name, scores in scored.items():
            entry[name] = measure(scores, prompts, negatives)
            matrices[f"{kind}/{name}"] = scores
        results[kind] = entry
        line = " ".join(
            f"{k}={v['accuracy']:.3f}[{v['ci_low']:.3f}] hard={v['hard']['accuracy']:.3f}[{v['hard']['ci_low']:.3f}]"
            for k, v in entry.items()
        )
        print(f"{kind}: {line}", flush=True)

    report = {
        "n": len(candidates),
        "seed": args.seed,
        "prompt_model": "pixai-v0.9",
        "providers": judge.providers,
        "siglip_device": siglip.device if siglip else None,
        "elapsed_s": round(time.time() - started, 1),
        "preparation_s": {k: round(v, 1) for k, v in samples["seconds"].items()},
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.matrices:
        np.savez_compressed(args.matrices, **matrices)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
