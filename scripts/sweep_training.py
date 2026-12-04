"""複数の学習条件を並列に学習・評価し、M1〜M6の比較表を出す開発用スクリプト。

学習は1プロセス1コアで動くため、条件ごとにプロセスを分けると時間はほぼ増えない。
結果は `<out>/<名前>/` に保存する(Git管理外のexperiments/を推奨)。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# 条件の短縮キー -> 設定の置き場所
REWARD_KEYS = {"tm": "text_match", "attr": "text_attr", "align": "text_align"}


# {"責務": "'名前:キー=値,...' を設定JSONの辞書にする", "引数": "spec: 条件の文字列, base_weights: 既定の学習重み", "戻り値": "(名前, 設定dict, 反復数)", "エラー": "未知のキーはValueError", "補足": "キーはenc(text_encoder_id)・gain(text_gain)・hidden(policy_hidden)・ti(text_stage_interaction)・tm(text_match)・attr(text_attr)・align(text_align)・iter(反復数)"}
def parse_spec(spec: str, base_weights: dict[str, float]) -> tuple[str, dict, int | None]:
    name, _, rest = spec.partition(":")
    config: dict = {}
    weights = dict(base_weights)
    iterations = None
    for item in filter(None, rest.split(",")):
        key, _, value = item.partition("=")
        if key == "gain":
            config["text_gain"] = float(value)
        elif key == "enc":
            config["text_encoder_id"] = value
        elif key == "ti":
            config["text_stage_interaction"] = value not in ("0", "false")
        elif key == "hidden":
            config["policy_hidden"] = int(value)
        elif key in REWARD_KEYS:
            weights[REWARD_KEYS[key]] = float(value)
        elif key == "iter":
            iterations = int(value)
        else:
            raise ValueError(f"未知のキー: {key}")
    if weights != base_weights:
        config["reward"] = {"training_weights": weights}
    return name, config, iterations


# {"責務": "標準出力から最後のJSONオブジェクトを取り出す", "引数": "text: 標準出力", "戻り値": "dict。無ければ空dict"}
def last_json(text: str) -> dict:
    decoder = json.JSONDecoder()
    found: dict = {}
    for index, char in enumerate(text):
        if char == "{":
            try:
                obj, _ = decoder.raw_decode(text[index:])
            except ValueError:
                continue
            if isinstance(obj, dict) and "verdict" in obj:
                found = obj
    return found


# {"責務": "1条件の学習と評価を実行する", "引数": "dataset: Dataset, out: 出力先, spec: 条件, iterations: 既定の反復数, seed: 乱数", "戻り値": "(名前, 評価dict)", "副作用": "outへ学習結果を書く"}
def run_one(
    dataset: str, out: Path, spec: str, iterations: int, seed: int, base: dict
) -> tuple[str, dict]:
    name, config, own_iterations = parse_spec(spec, base)
    directory = out / name
    directory.mkdir(parents=True, exist_ok=True)
    config_path = directory / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    python = [sys.executable, "-m", "image_drawer.training"]
    train = [*python, "train", dataset, "--config", str(config_path), "--seed", str(seed),
             "--iterations", str(own_iterations or iterations), "--output-dir", str(directory / "run")]  # fmt: skip
    if subprocess.run(train, capture_output=True, text=True).returncode != 0:
        return name, {"verdict": "train_failed"}
    done = subprocess.run([*python, "evaluate", str(directory / "run"), "--dataset", dataset],
                          capture_output=True, text=True)  # fmt: skip
    result = last_json(done.stdout) or {"verdict": "eval_failed"}
    (directory / "eval.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return name, result


# {"責務": "比較表(Markdown)を作る", "引数": "results: (名前, 評価dict)のリスト", "戻り値": "表の文字列"}
def format_table(results: list[tuple[str, dict]]) -> str:
    head = "| 条件 | 判定 | M1 | M2 | M3 | M4 | M5 | M6 | M3改善 | M4改善 | M5マージン | M5下限 |"
    rows = [head, "|" + " --- |" * 12]
    for name, r in results:
        passed, v = r.get("passed", {}), r.get("values", {})
        marks = [("○" if passed.get(f"M{i}") else "×") if passed else "-" for i in range(1, 7)]
        nums = [
            v.get(k)
            for k in ("m3_mean_gain", "m4_mean_gain", "m5_margin_mean", "m5_margin_ci_lower")
        ]
        cells = [f"{n:+.4f}" if isinstance(n, float) else "-" for n in nums]
        rows.append("| " + " | ".join([name, str(r.get("verdict")), *marks, *cells]) + " |")
    return "\n".join(rows)


# {"責務": "条件を並列に実行して表を出す", "戻り値": "終了コード", "副作用": "学習結果の保存とsummary.mdの書き込み"}
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset")
    ap.add_argument(
        "specs",
        nargs="+",
        help="名前:enc=multi-e5-lexicon-v1,gain=10,tm=4,attr=2,hidden=64,iter=400 の形式",
    )
    ap.add_argument("--out", type=Path, default=Path("experiments/sweep"))
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3, help="並列数(コア数以下)")
    args = ap.parse_args(argv)
    from image_drawer.training import RewardConfig

    base = dict(RewardConfig().training_weights)
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(run_one, args.dataset, args.out, s, args.iterations, args.seed, base)
            for s in args.specs
        ]
        results = [f.result() for f in futures]
    table = format_table(results)
    (args.out / "summary.md").write_text(table + "\n", encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
