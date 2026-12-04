"""教師描画器の品質を測る開発用スクリプト。白紙・ランダムな筆との比較と、再生の決定性を確認する。"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import statistics
from pathlib import Path

import numpy as np
from PIL import Image

from image_drawer.teacher import TeacherPainter
from image_drawer.teacher.painter import STAGES
from image_drawer.training.stroke_geometry import StrokeShape


# {"責務": "見本との平均絶対差(0〜1)", "引数": "image: 画像, ref: 見本", "戻り値": "小さいほど近い"}
def mae(image: np.ndarray, ref: np.ndarray) -> float:
    return float(np.abs(image.astype(np.float64) - ref).mean() / 255.0)


# {"責務": "同じ筆数のランダムな筆(位置・色・太さ)で描いた画像との差を測る基準", "引数": "ref: 見本, strokes: 筆数, rng: 乱数", "戻り値": "MAE"}
def random_baseline(ref: np.ndarray, strokes: int, rng: random.Random) -> float:
    side = ref.shape[0]
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    from PIL import ImageDraw

    draw = ImageDraw.Draw(canvas)
    for _ in range(strokes):
        x, y, r = rng.randrange(side), rng.randrange(side), rng.randrange(1, 5)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=tuple(rng.randrange(256) for _ in range(3)))
    return mae(np.asarray(canvas), ref)


# {"責務": "測定を実行して表を出す", "戻り値": "終了コード", "副作用": "--outへJSONを保存"}
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", default="data/pixiv/images/*.webp")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--side", type=int, default=64)
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--semantic", action="store_true", help="SigLIP2の意味的類似度も測る(重みが必要)"
    )
    ap.add_argument("--grid", type=int, help="指定すると、筆を行動符号(格子G)へ量子化して描く")
    ap.add_argument(
        "--lengths", default="1,2,3,5,8,13", help="量子化の長さ段階(格子単位、カンマ区切り)"
    )
    ap.add_argument("--segments", type=int, default=4, help="量子化の1筆あたりの最大線分数K")
    args = ap.parse_args(argv)
    shape = (
        StrokeShape(args.grid, args.segments, tuple(int(n) for n in args.lengths.split(",")))
        if args.grid
        else None
    )
    rng = random.Random(0)
    files = rng.sample(sorted(glob.glob(args.images)), args.n)
    rows, stage_mae = [], {s: [] for s in STAGES}
    deterministic = True
    scorer = None
    if args.semantic:
        from image_drawer.training.perceptual import SigLIPAlignScorer

        scorer = SigLIPAlignScorer()
    semantic: list[tuple[float, float, float]] = []
    for index, path in enumerate(files):
        image = Image.open(path).convert("RGB")
        result = TeacherPainter(args.side, stroke_shape=shape).paint(image)
        again = TeacherPainter(args.side, stroke_shape=shape).paint(image)
        digest = lambda r: hashlib.sha256(
            json.dumps([[a.type, a.payload] for a in r.actions], sort_keys=True).encode()
            + r.image.tobytes()
        ).hexdigest()  # noqa: E731
        deterministic &= digest(result) == digest(again)
        ref = np.asarray(image.resize((args.side, args.side), Image.Resampling.BOX), dtype=np.uint8)
        if scorer is not None:
            big = lambda a: (
                np.asarray(
                    Image.fromarray(a).resize((384, 384), Image.Resampling.NEAREST),
                    dtype=np.float64,
                )
                / 255.0
            )  # noqa: E731
            target = scorer.image_embedding(
                np.asarray(image.resize((384, 384), Image.Resampling.BICUBIC), dtype=np.float64)
                / 255.0
            )
            semantic.append(
                tuple(
                    float(scorer.image_embedding(big(a)) @ target)
                    for a in (result.image, ref, np.full_like(ref, 255))
                )
            )
        white = mae(np.full_like(ref, 255), ref)
        strokes = sum(a.type == "stroke_v2" for a in result.actions)
        for report in result.reports:
            stage_mae[report.stage].append(report.mae)
        rows.append({"white": white, "random": random_baseline(ref, strokes, rng), "final": result.reports[-1].mae,
                     "strokes": strokes, "rejected": result.rejected})  # fmt: skip
    mean = lambda key: statistics.mean(r[key] for r in rows)  # noqa: E731
    print(f"{args.n}枚 / {args.side}px / 再生の決定性: {'一致' if deterministic else '不一致'}")
    print(
        f"白紙のMAE {mean('white'):.3f} / 同じ筆数のランダム {mean('random'):.3f} / 教師の完成 {mean('final'):.3f}"
    )
    print(
        f"筆数 平均{mean('strokes'):.0f}  拒否 平均{mean('rejected'):.1f}  教師が白紙より近い {sum(r['final'] < r['white'] for r in rows)}/{args.n}枚  ランダムより近い {sum(r['final'] < r['random'] for r in rows)}/{args.n}枚"
    )
    print(
        "工程ごとのMAE(平均): "
        + " → ".join(f"{s} {statistics.mean(v):.3f}" for s, v in stage_mae.items())
    )
    if semantic:
        m = [statistics.mean(x[i] for x in semantic) for i in range(3)]
        print(
            f"意味的な類似度(SigLIP2 cos): 教師の完成 {m[0]:.3f} / 見本を{args.side}pxに縮めただけ(上限の目安) {m[1]:.3f} / 白紙 {m[2]:.3f}"
        )
    if args.out:
        args.out.write_text(
            json.dumps({"rows": rows, "deterministic": deterministic}, ensure_ascii=False),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
