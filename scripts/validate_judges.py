"""審査員(破綻・美的)が、人が描いた画像と人工の崩しを見分けられるかをAUCで測る開発用スクリプト。

採用は知名度でなく、この測定で決める。結果は表で標準出力へ出し、--outへJSONを保存できる。
"""

from __future__ import annotations

import argparse
import glob
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


# {"責務": "人工の崩しを作る関数群を返す", "引数": "rng: 乱数", "戻り値": "名前→(画像→画像)"}
def distortions(rng: random.Random) -> dict:
    np_rng = np.random.default_rng(rng.randrange(1 << 30))

    # {"責務": "局所的にゆがめる", "引数": "im: RGB画像", "戻り値": "ゆがんだ画像"}
    def warp(im: Image.Image) -> Image.Image:
        a, (w, h) = np.asarray(im), im.size
        field = [
            np.asarray(
                Image.fromarray(
                    (np_rng.standard_normal((h // 16 + 2, w // 16 + 2)) * 18).astype(np.float32)
                ).resize((w, h), Image.Resampling.BICUBIC)
            )
            for _ in range(2)
        ]
        yy, xx = np.mgrid[0:h, 0:w]
        return Image.fromarray(
            a[
                np.clip(yy + field[1], 0, h - 1).astype(int),
                np.clip(xx + field[0], 0, w - 1).astype(int),
            ]
        )

    # {"責務": "左上の領域を3か所へコピーする", "引数": "im: RGB画像", "戻り値": "コピー後の画像"}
    def duplicate(im: Image.Image) -> Image.Image:
        w, h = im.size
        out, block = im.copy(), im.crop((0, 0, w // 3, h // 3))
        for _ in range(3):
            out.paste(block, (rng.randrange(w * 2 // 3), rng.randrange(h * 2 // 3)))
        return out

    return {
        "局所ゆがみ": warp,
        "領域コピー": duplicate,
        "強いぼかし": lambda im: im.filter(ImageFilter.GaussianBlur(6)),
    }


# {"責務": "値の分布から、崩し画像が参照より低い確率(AUC)を求める", "引数": "good: 参照の値, bad: 崩しの値", "戻り値": "0〜1。0.5は見分けなし"}
def auc_lower(good: list[float], bad: list[float]) -> float:
    return float(np.mean([[b < g for g in good] for b in bad]))


# {"責務": "全審査員のAUC表を作る", "戻り値": "終了コード"}
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", default="data/pixiv/images/*.webp")
    ap.add_argument("--n", type=int, default=20, help="参照画像の枚数")
    ap.add_argument(
        "--judges", nargs="+", default=["corruption", "kawai"], choices=["corruption", "kawai"]
    )
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    from image_drawer.evaluation.judges import CorruptionJudge, JudgeEnsemble, KawaiAestheticJudge

    makers = {"corruption": CorruptionJudge, "kawai": KawaiAestheticJudge}
    ensemble = JudgeEnsemble([makers[k]() for k in args.judges])
    rng = random.Random(0)
    refs = [
        Image.open(f).convert("RGB") for f in rng.sample(sorted(glob.glob(args.images)), args.n)
    ]
    good = [ensemble.values(im) for im in refs]
    result: dict = {}
    for dname, fn in distortions(rng).items():
        bad = [ensemble.values(fn(im)) for im in refs]
        for judge in ensemble.judges:
            result.setdefault(judge.name, {})[dname] = auc_lower(
                [g[judge.name] for g in good], [b[judge.name] for b in bad]
            )
    names = list(next(iter(result.values())))
    print("| 審査員 | " + " | ".join(names) + " |\n|" + " --- |" * (len(names) + 1))
    for judge, row in result.items():
        print(f"| {judge} | " + " | ".join(f"{row[n]:.2f}" for n in names) + " |")
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
