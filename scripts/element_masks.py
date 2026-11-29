"""画像から要素(髪・目・服・肌・背景)のマスクを作る検証ツール(Grounding DINO + SAM 2.1)。

文章で要素の枠を出し(Grounding DINO)、枠から領域を切る(SAM 2.1)。重みはゲートなしの公開モデル。
重い依存(torch・transformers)は任意で、リポジトリの必須依存にしない。
使い方: python scripts/element_masks.py --images <dir> --out <dir> --limit 20
出力: 画像ごとの重ね合わせPNGと、要素ごとの面積割合・色の集計(JSON)。学習データは外へ出さない。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from image_drawer.training.mask_consensus import consensus
from image_drawer.training.prompt_reward import color_shares_of

QUERIES = {
    "hair": "hair.",
    "eyes": "eyes.",
    "clothes": "clothes.",
    "skin": "face. skin.",
}
VARIANTS = {  # --consensus時に、要素ごとに試す問い合わせの言い換え
    "hair": ["hair.", "head hair.", "hairstyle."],
    "eyes": ["eyes.", "eye."],
    "clothes": ["clothes.", "clothing. outfit."],
    "skin": ["face. skin.", "face.", "skin."],
}
DETECTOR = "IDEA-Research/grounding-dino-base"
SEGMENTER = "facebook/sam2.1-hiera-small"
OVERLAY = {"hair": (255, 0, 0), "eyes": (0, 255, 0), "clothes": (0, 0, 255), "skin": (255, 255, 0)}


# {
#   責務: [ main: 画像ごとに要素のマスクを作り、重ね合わせ画像と集計を保存する ]
#   引数: [ argv: コマンドライン引数 ]
#   戻り値: [ code: 終了コード ]
# }
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", default="")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument(
        "--list",
        default="",
        help="対象画像のパスを1行ずつ書いたファイル(指定すれば--imagesより優先)",
    )
    parser.add_argument("--save-masks", action="store_true", help="要素ごとのマスクをnpzで保存する")
    parser.add_argument("--no-overlay", action="store_true", help="重ね合わせ画像を保存しない")
    parser.add_argument("--box-threshold", type=float, default=0.3)
    parser.add_argument("--elements", default="", help="対象の要素をカンマ区切りで絞る(省略で全部)")
    parser.add_argument(
        "--consensus",
        action="store_true",
        help="言い換えの問い合わせとSAMの複数候補を多数決で合成し、自信度も保存する",
    )
    args = parser.parse_args(argv)

    import torch
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        Sam2Model,
        Sam2Processor,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    det_proc = AutoProcessor.from_pretrained(DETECTOR)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(DETECTOR).to(device).eval()
    seg_proc = Sam2Processor.from_pretrained(SEGMENTER)
    segmenter = Sam2Model.from_pretrained(SEGMENTER).to(device).eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.list:
        paths = [
            Path(line.strip())
            for line in Path(args.list).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        paths = sorted(
            p
            for p in Path(args.images).iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        )
    report: list[dict[str, object]] = []
    for path in paths[: args.limit]:
        started = time.time()
        image = Image.open(path).convert("RGB")
        image.thumbnail((1024, 1024))
        masks: dict[str, np.ndarray] = {}
        qualities: dict[str, float] = {}
        rgb = np.asarray(image, dtype=np.float64) / 255.0
        for element, query in QUERIES.items():
            if args.elements and element not in args.elements.split(","):
                continue
            queries = VARIANTS[element] if args.consensus else [query]
            candidates: list[np.ndarray] = []
            weights: list[float] = []
            for text in queries:
                inputs = det_proc(images=image, text=text, return_tensors="pt").to(device)
                with torch.no_grad():
                    result = detector(**inputs)
                found = det_proc.post_process_grounded_object_detection(
                    result, inputs.input_ids, threshold=args.box_threshold, text_threshold=0.25,
                    target_sizes=[image.size[::-1]],
                )[0]  # fmt: skip
                if len(found["boxes"]) == 0:
                    continue
                boxes = [found["boxes"].cpu().tolist()]
                score = float(found["scores"].mean())
                seg_inputs = seg_proc(images=image, input_boxes=boxes, return_tensors="pt").to(
                    device
                )
                for multi in (False, True) if args.consensus else (False,):
                    with torch.no_grad():
                        seg = segmenter(**seg_inputs, multimask_output=multi)
                    mask = seg_proc.post_process_masks(
                        seg.pred_masks.cpu(), seg_inputs["original_sizes"]
                    )[0]
                    array = mask.numpy()  # (枠数, 候補数, H, W)
                    if multi:  # 枠ごとに予測IoUが最大の候補を選ぶ
                        best = seg.iou_scores.cpu().numpy()[0].argmax(axis=-1)
                        array = np.stack([array[i, j] for i, j in enumerate(best)])
                    candidates.append(array.reshape(-1, *array.shape[-2:]).any(axis=0))
                    weights.append(score)
            if not candidates:
                continue
            if args.consensus:
                merged, quality = consensus(candidates, rgb, weights)
                masks[element], qualities[element] = merged, quality.score
            else:
                masks[element] = candidates[0]
        if args.save_masks:  # 色の分類を後から差し替えて評価し直せるよう、マスクを保存する
            np.savez_compressed(
                out / f"{path.stem[:60]}.npz",
                **{k: np.packbits(v) for k, v in masks.items()},
                **{f"{k}__score": np.array(v) for k, v in qualities.items()},
                shape=np.array(image.size),
            )
        if not args.no_overlay:
            canvas = rgb * 255.0
            for element, mask in masks.items():
                canvas[mask] = 0.5 * canvas[mask] + 0.5 * np.array(OVERLAY[element])
            Image.fromarray(canvas.astype(np.uint8)).save(out / f"{path.stem[:40]}.png")
        report.append(
            {
                "image": path.name,
                "seconds": round(time.time() - started, 2),
                "quality": {k: round(v, 3) for k, v in qualities.items()},
                "area": {k: round(float(v.mean()), 4) for k, v in masks.items()},
                "colors": {  # 領域内の色の面積割合(白と無彩色の多い領域でも読めるよう全色を残す)
                    k: {
                        c: round(s, 3)
                        for c, s in color_shares_of(rgb[v][None]).items()
                        if s >= 0.02
                    }
                    for k, v in masks.items()
                    if v.any()
                },
            }
        )
        print(report[-1], flush=True)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
