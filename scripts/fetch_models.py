"""公開モデル(e5・WD ViT-large v3・PixAI v0.9)をmodels/へ取得する開発用スクリプト。

取得済みのファイルは再取得しない。e5はコード側のSHA-256と照合する。models/はGit管理外。
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

# 配置先 -> (Hugging Faceのリポジトリ, ファイル一覧)
MODELS = {
    "multilingual-e5-small-onnx": (
        "nixiesearch/multilingual-e5-small-onnx",
        ["model_opt2_QInt8.onnx", "tokenizer.json"],
    ),
    "taggers/wd-vit-large-v3": (
        "SmilingWolf/wd-vit-large-tagger-v3",
        ["model.onnx", "selected_tags.csv"],
    ),
    "siglip2-base": (
        "google/siglip2-base-patch16-224",
        [
            "config.json",
            "model.safetensors",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "tokenizer.model",
        ],
    ),
    "corrupt/caformer_s36_v0_focal": (
        "deepghs/ai_image_corrupted",
        ["caformer_s36_v0_focal/model.onnx", "caformer_s36_v0_focal/meta.json"],
    ),
    "taggers/pixai-v0.9": (
        "deepghs/pixai-tagger-v0.9-onnx",
        ["model.onnx", "selected_tags.csv"],
    ),
}


# {"責務": "1ファイルを取得して保存する", "引数": "repo: HFのリポジトリ, name: ファイル名, dest: 保存先", "副作用": "destへ書き込む", "エラー": "通信失敗時はurllibの例外"}
def fetch(repo: str, name: str, dest: Path) -> None:
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as res, tmp.open("wb") as out:
        while chunk := res.read(1 << 20):
            out.write(chunk)
    tmp.replace(dest)


# {"責務": "指定モデルを取得する", "戻り値": "終了コード(失敗があれば1)", "副作用": "models/へ書き込む"}
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("models"))
    ap.add_argument("--only", choices=list(MODELS), nargs="*", help="省略時は全て")
    args = ap.parse_args(argv)
    failed = 0
    for key in args.only or MODELS:
        repo, files = MODELS[key]
        for name in files:
            dest = args.root / key / Path(name).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists() and dest.stat().st_size:
                print(f"skip {dest}")
                continue
            try:
                fetch(repo, name, dest)
                print(f"ok   {dest} {hashlib.sha256(dest.read_bytes()).hexdigest()[:12]}")
            except Exception as exc:
                print(f"FAIL {dest}: {exc}", file=sys.stderr)
                failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
