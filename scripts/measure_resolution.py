"""S-0: 同じActionを大きいキャンバスで再生し、同じ絵になるかを測る。

小さいキャンバスで教師描画器が作ったActionの座標をk倍し、筆の太さの扱いを3通りで再生する。
再生結果を元の大きさへ平均で縮め、元の絵との平均絶対差(MAE)を比べる。学習はしない。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import statistics
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from image_drawer.dataset.normalize import EXTENSIONS, load_normalized
from image_drawer.drawing import DrawingAction, Engine
from image_drawer.drawing.catalog import BrushCatalog, default_catalog
from image_drawer.drawing.stage import Budget, judge_style_intent
from image_drawer.drawing.stage.controller import StageController
from image_drawer.teacher import TeacherPainter
from image_drawer.teacher.painter import SIZE_PX, size_level

RULES = ("fixed", "nearest_level", "proportional")


# {
#   責務: [ scale_q8: q8の画素座標を、画素中心の対応を保ってk倍のキャンバスへ移す ]
#   処理: [ 画素iは区間[i-0.5, i+0.5]を覆うため、(v+128)*k-128にして端へクリップする ]
#   引数: [ value_q8: 元の座標, k: 倍率(整数), side: 元の一辺 ]
#   戻り値: [ scaled: k倍キャンバスのq8座標 ]
# }
def scale_q8(value_q8: int, k: int, side: int) -> int:
    return min((side * k - 1) * 256, max(0, (value_q8 + 128) * k - 128))


# {
#   責務: [ scale_action: Action1個をk倍のキャンバス用へ変える ]
#   処理: [ 1: 筆跡は座標をk倍 2: nearest_level規則では太さの段階を、k倍の太さに最も近い段階へ置き換える 3: 他は変えない ]
#   引数: [ action: 元のAction, k: 倍率, side: 元の一辺, rule: RULESの1つ ]
#   戻り値: [ action: 変換後のDrawingAction ]
# }
def scale_action(action: DrawingAction, k: int, side: int, rule: str) -> DrawingAction:
    payload = action.payload
    if "samples" in payload:
        samples = [
            {**s, "x_q8": scale_q8(s["x_q8"], k, side), "y_q8": scale_q8(s["y_q8"], k, side)}
            for s in payload["samples"]
        ]
        payload = {**payload, "samples": samples}
    elif action.type == "set_brush_params" and rule == "nearest_level":
        payload = {**payload, "size_level_id": size_level(SIZE_PX[payload["size_level_id"]] * k)}
    return DrawingAction(action.type, payload, "model", None, None)


# {"責務": "太さの段階表をk倍にした段階表を作る", "引数": "k: 倍率", "戻り値": "BrushCatalog(段階番号は同じで太さだけk倍)"}
def scaled_catalog(k: int) -> BrushCatalog:
    base = default_catalog()
    return dataclasses.replace(base, size_px=tuple(px * k for px in base.size_px))


# {
#   責務: [ replay: Action列をk倍のキャンバスで再生する ]
#   処理: [ 1: 規則に応じた段階表でEngineを作る 2: 工程Controllerへ順に提案する ]
#   引数: [ actions: 元のAction列, side: 元の一辺, k: 倍率, rule: RULESの1つ, seed: エンジンのseed ]
#   戻り値: [ result: (RGB画像, 拒否されたActionの数) ]
# }
def replay(
    actions: list, side: int, k: int, rule: str, seed: int = 0
) -> tuple[NDArray[np.uint8], int]:
    catalog = scaled_catalog(k) if rule == "proportional" else None
    engine = Engine(side * k, side * k, seed=seed, catalog=catalog)
    controller = StageController(engine, judge_style_intent(""), Budget(19900, None))
    rejected = sum(not controller.propose(scale_action(a, k, side, rule)).accepted for a in actions)
    r = engine.render()
    rgb = np.frombuffer(r.rgba, dtype=np.uint8).reshape(r.height, r.width, 4)[..., :3]
    return rgb.copy(), rejected


# {"責務": "k倍の画像を平均で元の大きさへ縮めて、元の絵との平均絶対差(0〜1)を返す", "引数": "large: k倍の画像, base: 元の画像", "戻り値": "MAE"}
def shrunk_mae(large: NDArray[np.uint8], base: NDArray[np.uint8]) -> float:
    side = base.shape[0]
    small = Image.fromarray(large).resize((side, side), Image.Resampling.BOX)
    return float(np.abs(np.asarray(small, dtype=np.float64) - base).mean() / 255.0)


# {
#   責務: [ skip_reason: 読めなかった画像の除外理由を、パスを含まない固定の理由コードにする ]
#   処理: [ 1: Pillowの画素数超過の例外なら pixels_exceeded 2: load_normalized の画素数超過・アニメーションの文言で分ける 3: それ以外は unreadable ]
#   引数: [ error: load_normalized が投げた例外、または Image.DecompressionBombError ]
#   戻り値: [ code: animated_or_multiframe / pixels_exceeded / unreadable ]
# }
def skip_reason(error: BaseException) -> str:
    if isinstance(error, Image.DecompressionBombError):
        return "pixels_exceeded"
    message = str(error)
    if "max_pixels" in message:
        return "pixels_exceeded"
    if "animated" in message:
        return "animated_or_multiframe"
    return "unreadable"


# {
#   責務: [ main: 実画像を抽出して、倍率と太さの規則ごとの差を測る ]
#   処理: [ 1: 引数、描画できる大きさ、画像数を検査する 2: 画像を読み、読めないもの（ValueError）は除外して理由を数える 3: 有効な画像ごとに教師の描き順を作り、倍率と規則ごとに再生して差を集計する ]
#   エラー: [ 再生でActionが拒否された場合と、等倍の再生が一致しない場合はRuntimeError。有効画像が--n枚に届かない場合はargparseの終了 ]
#   引数: [ argv: コマンド引数 ]
#   戻り値: [ code: 終了コード ]
#   副作用: [ --outへ集計値を書く(画像は保存しない) ]
# }
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--side", type=int, default=64)
    ap.add_argument("--factors", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.n < 1 or args.side < 1:
        ap.error("--nと--sideは1以上にしてください")
    if min(args.factors) < 2 or len(set(args.factors)) != len(args.factors):
        ap.error("--factorsは重複のない2以上の整数にしてください")
    try:
        # 描画器の上限(キャンバス・層の面積)と、教師描画器が扱える一辺かを、画像を読む前に確かめる
        for k in args.factors:
            replay([], args.side, k, "fixed")
        TeacherPainter(args.side).paint(np.full((args.side, args.side, 3), 255, dtype=np.uint8))
    except ValueError as error:
        ap.error(f"この--sideと--factorsは使えません: {error}")
    files = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in EXTENSIONS)
    if len(files) < args.n:
        ap.error(f"画像が足りません: {len(files)}枚 < --n {args.n}")
    random.Random(args.seed).shuffle(files)
    rows: dict = {f"x{k}/{rule}": [] for k in args.factors for rule in RULES}
    white = []
    # 読めない画像（アニメーションGIFや壊れたファイル）は除外して理由を数え、有効な--n枚になるまで次へ進む
    skipped_reasons: dict[str, int] = {}
    valid = 0
    for path in files:
        if valid >= args.n:
            break
        try:
            source = load_normalized(path)
        except (ValueError, Image.DecompressionBombError) as error:
            # ファイル名・絶対パスは含めず、固定の理由コードだけを数える（私的なパスを報告へ出さないため）
            reason = skip_reason(error)
            skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1
            continue
        valid += 1
        result = TeacherPainter(args.side).paint(source)
        base, rejected = replay(result.actions, args.side, 1, "fixed")
        if rejected or not np.array_equal(base, result.image):
            raise RuntimeError("等倍の再生が教師の絵と一致しません")
        white.append(shrunk_mae(np.full_like(base, 255), base))
        for k in args.factors:
            for rule in RULES:
                large, rejected = replay(result.actions, args.side, k, rule)
                if rejected:
                    # 一部が欠けた再生は同じ絵の比較にならないため、集計しない
                    raise RuntimeError(f"{rule}のx{k}で{rejected}個のActionが拒否されました")
                rows[f"x{k}/{rule}"].append(shrunk_mae(large, base))
        print(f"{valid}/{args.n}", flush=True)
    if valid < args.n:
        ap.error(
            f"読める画像が足りません: 有効{valid}枚 < --n {args.n}（除外{sum(skipped_reasons.values())}枚）"
        )
    report = {
        "n": len(white),
        "side": args.side,
        "seed": args.seed,
        "skipped": {"count": sum(skipped_reasons.values()), "reasons": skipped_reasons},
        "white_mae": statistics.mean(white),
        "results": {
            name: {
                "mae": statistics.mean(values),
                "mae_max": max(values),
            }
            for name, values in rows.items()
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
