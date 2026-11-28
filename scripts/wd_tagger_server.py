"""WD ViT-large tagger v3 を、PixAI互換の形で返すローカルHTTPサーバー。

HuggingFaceのキャッシュにあるONNX(SmilingWolf/wd-vit-large-tagger-v3)を、CPUで動かす。
ネットワークからは何も取得しない(キャッシュに無ければ起動を失敗させる)。
onnxruntime・Pillow・numpyが入った環境(例: K:/sd/external/pixai_tagger の .venv)で実行する。

    python scripts/wd_tagger_server.py --port 7863
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_ID = "SmilingWolf/wd-vit-large-tagger-v3"
MAX_BODY = 32 * 1024 * 1024
_CATEGORY = {0: "general", 4: "character", 9: "rating"}  # selected_tags.csvのcategory


# {
#   責務: [ find_model_dir: HFキャッシュからモデルのsnapshotを探す。無ければ例外 ]
#   引数: [ ]
#   戻り値: [ path: model.onnxとselected_tags.csvのあるディレクトリ ]
# }
def find_model_dir() -> Path:
    roots = [
        os.environ.get("HF_HUB_CACHE"),
        os.environ.get("HF_HOME") and str(Path(os.environ["HF_HOME"]) / "hub"),
        str(Path.home() / ".cache" / "huggingface" / "hub"),
        "F:/from_C/.cache/huggingface/hub",
    ]
    for root in filter(None, roots):
        snapshots = Path(root) / "models--SmilingWolf--wd-vit-large-tagger-v3" / "snapshots"
        for candidate in sorted(snapshots.glob("*")) if snapshots.is_dir() else []:
            if (candidate / "model.onnx").is_file() and (candidate / "selected_tags.csv").is_file():
                return candidate
    raise FileNotFoundError("wd-vit-large-tagger-v3 がHFキャッシュにありません(取得は行いません)")


class WdTagger:
    def __init__(self, model_dir: Path) -> None:
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.side = int(self.session.get_inputs()[0].shape[1])
        with (model_dir / "selected_tags.csv").open(encoding="utf-8", newline="") as handle:
            self.tags = [(row["name"], int(row["category"])) for row in csv.DictReader(handle)]
        self.lock = threading.Lock()

    # 白で正方形に埋め、モデルの入力サイズへ縮め、BGRのfloat32(0〜255)にする
    def _prepare(self, data: bytes) -> np.ndarray:
        image = Image.open(io.BytesIO(data))
        rgba = image.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        canvas.alpha_composite(rgba)
        rgb = canvas.convert("RGB")
        side = max(rgb.size)
        square = Image.new("RGB", (side, side), (255, 255, 255))
        square.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
        square = square.resize((self.side, self.side), Image.BICUBIC)
        array = np.asarray(square, dtype=np.float32)[:, :, ::-1]
        return np.expand_dims(array, 0)

    # {
    #   責務: [ interrogate: 画像のタグを閾値以上で返す。ratingは最大のものだけ ]
    #   戻り値: [ result: PixAI互換のJSON(caption・tags) ]
    # }
    def interrogate(self, data: bytes, threshold: float, character_threshold: float) -> dict:
        with self.lock:
            scores = self.session.run(None, {self.input_name: self._prepare(data)})[0][0]
        general: dict[str, float] = {}
        character: dict[str, float] = {}
        rating: dict[str, float] = {}
        for (name, category), score in zip(self.tags, scores, strict=False):
            kind = _CATEGORY.get(category)
            if kind == "general" and score >= threshold:
                general[name] = float(score)
            elif kind == "character" and score >= character_threshold:
                character[name] = float(score)
            elif kind == "rating":
                rating[name] = float(score)
        top = max(rating, key=rating.get) if rating else None
        ordered = sorted({**character, **general}, key=lambda n: -{**character, **general}[n])
        return {
            "caption": ", ".join(ordered),
            "model": MODEL_ID,
            "tags": {
                "general": general,
                "character": character,
                "rating": {top: rating[top]} if top else {},
            },
        }


def make_handler(tagger: WdTagger) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            self._send(200, {"status": "ok", "model": MODEL_ID})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                self._send(413, {"error": "body size"})
                return
            try:
                request = json.loads(self.rfile.read(length))
                encoded = request["image"]
                if encoded.startswith("data:") and "," in encoded:
                    encoded = encoded.split(",", 1)[1]
                data = base64.b64decode(encoded, validate=True)
                threshold = float(request.get("threshold", 0.35))
                character = float(request.get("character_threshold", 0.85))
                self._send(200, tagger.interrogate(data, threshold, character))
            except (KeyError, ValueError, TypeError, OSError) as error:
                self._send(400, {"error": str(error)[:200]})

        def log_message(self, *args: object) -> None:  # 画像の内容を出さないので静かにする
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7863)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        raise SystemExit("ローカルホスト以外では待ち受けません")
    tagger = WdTagger(find_model_dir())
    ThreadingHTTPServer((args.host, args.port), make_handler(tagger)).serve_forever()


if __name__ == "__main__":
    main()
