"""学習データを縮小して、1ファイル95MB以下の連番ZIPに分ける(受け渡しリポジトリ用)。

画像は長辺を縮小したJPEGにし、乱数で選んだ順に詰め、総量の上限で止める。ファイル名はハッシュにする。
出力(ZIPとmanifest)はGit管理外のフォルダへ書く。元画像は読むだけ。
使い方: python scripts/make_cloud_pack.py --src F:/traindata_img --out <dir> --max-mb 500 --prefix data_20261130
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
import zipfile
from pathlib import Path

from PIL import Image

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
PART_LIMIT = 90 * 2**20  # 1パートの上限(受け渡しの上限95MBに余裕を持たせる)
ZIP_OVERHEAD = 200  # 1ファイルあたりのZIP見出しの概算


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# {
#   責務: [ pack: 画像を縮小し、PART_LIMIT以下の連番ZIPに分けて詰め、各パートのSHA-256つきmanifestを返す ]
#   処理: [ 1: 拡張子で絞って乱数で並べる 2: 縮小JPEGへ変換 3: パートが上限を超える前に次のパートへ 4: 総量の上限で止める 5: 各パートのSHA-256を計算 ]
#   引数: [ src: 入力フォルダ、out_dir: 出力先、max_bytes: 総量の上限、prefix: ZIP名の接頭辞、edge: 長辺px、seed: 乱数 ]
#   戻り値: [ manifest: 件数・総バイト・パートごとの名前・サイズ・SHA-256 ]
#   副作用: [ out_dirへZIPとmanifest.jsonを書く。元画像は読むだけ ]
# }
def pack(
    src: Path, out_dir: Path, max_bytes: int, prefix: str, edge: int = 768, seed: int = 0
) -> dict:
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTENSIONS)
    random.Random(seed).shuffle(files)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts: list[Path] = []
    archive: zipfile.ZipFile | None = None
    part_bytes = total = count = 0
    for path in files:
        try:
            image = Image.open(path).convert("RGB")
        except Exception:  # noqa: BLE001 - 壊れた画像は飛ばす
            continue
        image.thumbnail((edge, edge))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=88)
        data = buffer.getvalue()
        size = len(data) + ZIP_OVERHEAD
        if total + size > max_bytes:
            break
        if archive is None or part_bytes + size > PART_LIMIT:
            if archive is not None:
                archive.close()
            parts.append(out_dir / f"{prefix}_part{len(parts) + 1:03d}.zip")
            archive = zipfile.ZipFile(parts[-1], "w", zipfile.ZIP_STORED)
            part_bytes = 0
        name = hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:16] + ".jpg"
        archive.writestr(name, data)
        part_bytes += size
        total += size
        count += 1
    if archive is not None:
        archive.close()
    manifest = {
        "count": count,
        "bytes": total,
        "parts": [{"name": p.name, "bytes": p.stat().st_size, "sha256": _sha256(p)} for p in parts],
    }
    (out_dir / f"{prefix}_manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-mb", type=int, default=500)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--edge", type=int, default=768)
    args = parser.parse_args()
    manifest = pack(Path(args.src), Path(args.out), args.max_mb * 2**20, args.prefix, args.edge)
    print(f"{manifest['count']}枚 {manifest['bytes'] / 2**20:.0f}MB {len(manifest['parts'])}パート")
    return 0


if __name__ == "__main__":
    sys.exit(main())
