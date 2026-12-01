"""同じプロンプトで、比較用の参照画像(Illustrious等のSDXL系)をCPUで生成する開発用スクリプト。

プロンプトはDatasetの分割(既定はtest)から取り、英語のタグ部分だけを参照モデルへ渡す。
重みは `models/reference/` に置く(Git管理外)。結果は `<out>/<モデル名>/` へ保存する。
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

PROMPT_PREFIX = "masterpiece, best quality, newest, absurdres, highres, "
NEGATIVE = "worst quality, low quality, bad anatomy, bad hands, extra digits, jpeg artifacts, signature, watermark, blurry"
SIZES = {"縦長": (768, 1024), "横長": (1024, 768), "正方形": (896, 896)}


# {"責務": "学習用プロンプトから、英語タグだけを取り出す", "引数": "prompt: 日本語の構造化プロンプト", "戻り値": "(タグ文字列, 向き)", "処理": "先頭の色・構図の文を除き、'区分: タグ列'の右辺をつなぐ"}
def extract_tags(prompt: str) -> tuple[str, str]:
    orientation = next((k for k in SIZES if k in prompt.split("。")[0]), "縦長")
    tags: list[str] = []
    for sentence in prompt.split("。")[1:]:
        if ": " in sentence:
            tags.append(sentence.split(": ", 1)[1].strip())
    cleaned = ", ".join(t for t in tags if t)
    return re.sub(r"\s+", " ", cleaned), orientation


# {"責務": "参照モデルでテスト分割のプロンプトの画像を生成する", "戻り値": "終了コード", "副作用": "画像とprompts.jsonlを書き込む"}
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="models/reference/配下のsafetensors")
    ap.add_argument("--dataset", type=Path, default=Path("datasets/wd800"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--cfg", type=float, default=5.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("experiments/reference"))
    args = ap.parse_args(argv)

    import torch
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionXLPipeline

    from image_drawer.dataset import iter_samples

    name = Path(args.model).stem
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    pipe = StableDiffusionXLPipeline.from_single_file(args.model, torch_dtype=torch.bfloat16)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    log = (out / "prompts.jsonl").open("a", encoding="utf-8")
    done = 0
    for policy_input, _ in iter_samples(args.dataset, args.split):
        if done >= args.n:
            break
        target = out / f"{policy_input.image_id}.png"
        if target.exists():
            done += 1
            continue
        tags, orientation = extract_tags(policy_input.prompt)
        width, height = SIZES[orientation]
        start = time.time()
        image = pipe(
            prompt=PROMPT_PREFIX + tags, negative_prompt=NEGATIVE, width=width, height=height,
            num_inference_steps=args.steps, guidance_scale=args.cfg,
            generator=torch.Generator("cpu").manual_seed(args.seed),
        ).images[0]  # fmt: skip
        image.save(target)
        seconds = round(time.time() - start, 1)
        log.write(
            json.dumps(
                {
                    "image_id": policy_input.image_id,
                    "tags": tags,
                    "size": [width, height],
                    "seconds": seconds,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        log.flush()
        print(f"{policy_input.image_id} {width}x{height} {seconds}s", flush=True)
        done += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
