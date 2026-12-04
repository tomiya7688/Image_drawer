"""data_transfarで受け取った画像アーカイブを、容量を抑えて取り込む開発用スクリプト。

SHA-256を照合し、アーカイブ内の画像を展開せずにメモリ上でwebpへ変換して保存する。
元のjpg/pngはディスクに書かない。保存先は `data/received/<名前>/` (Git管理外)。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import tarfile
import zipfile
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
WEBP_QUALITY = 85


# {"責務": "ファイルのSHA-256を計算する", "引数": "path: 対象ファイル", "戻り値": "16進のハッシュ文字列"}
def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# {"責務": "画像bytesを非可逆webpへ変換する", "引数": "data: 元画像のbytes", "戻り値": "webpのbytes", "エラー": "画像として読めない場合はPILの例外"}
def to_webp(data: bytes) -> bytes:
    with Image.open(io.BytesIO(data)) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "WEBP", quality=WEBP_QUALITY, method=6)
        return buf.getvalue()


# {"責務": "アーカイブ内の相対パスが展開先の外へ出ないか検査する", "引数": "name: アーカイブ内のパス", "戻り値": "安全な相対Path", "エラー": "絶対パスや..を含む場合はValueError"}
def safe_relative(name: str) -> Path:
    p = Path(name)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"unsafe path: {name}")
    return p


# {"責務": "アーカイブの(パス, bytes取得関数)を順に返す", "引数": "archive: tarまたはzip", "戻り値": "(名前, bytesを返す関数)のイテレータ"}
def iter_members(archive: Path):
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if not info.is_dir():
                    yield info.filename, (lambda i=info: zf.read(i))
    else:
        with tarfile.open(archive) as tf:
            for m in tf:
                if m.isfile():
                    yield m.name, (lambda m=m: tf.extractfile(m).read())


# {"責務": "アーカイブを検証して、画像をwebpで保存する", "引数": "archive: 受け取った1パート, out: 保存先, expected_sha256: 期待ハッシュ", "戻り値": "(webp数, 変換失敗数, その他スキップ数)", "副作用": "outへwebpを書く", "エラー": "ハッシュ不一致時はValueError"}
def ingest(archive: Path, out: Path, expected_sha256: str | None) -> tuple[int, int, int]:
    actual = sha256_of(archive)
    if expected_sha256 and actual != expected_sha256.lower():
        raise ValueError(f"SHA-256不一致: {actual}")
    print(f"sha256 {actual}")
    done = failed = skipped = 0
    for name, read in iter_members(archive):
        rel = safe_relative(name)
        if rel.suffix.lower() not in IMAGE_SUFFIXES:
            skipped += 1
            continue
        dest = (out / rel).with_suffix(".webp")
        try:
            data = read()
            webp = data if rel.suffix.lower() == ".webp" else to_webp(data)
        except Exception as exc:
            print(f"skip {name}: {exc}", file=sys.stderr)
            failed += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(webp)
        done += 1
    return done, failed, skipped


# {"責務": "コマンドライン入口", "引数": "argv: 引数", "戻り値": "終了コード", "副作用": "画像を保存。--delete指定時は受け取ったアーカイブを削除"}
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--name", required=True, help="data/received/配下の保存名")
    ap.add_argument("--sha256", help="TRANSFER_LOG.mdのハッシュ(省略時は照合しない)")
    ap.add_argument("--out-root", type=Path, default=Path("data/received"))
    ap.add_argument("--delete", action="store_true", help="成功後に受け取ったアーカイブを削除する")
    args = ap.parse_args(argv)
    done, failed, skipped = ingest(args.archive, args.out_root / args.name, args.sha256)
    print(f"webp {done} / 変換失敗 {failed} / 画像以外スキップ {skipped}")
    if args.delete and failed == 0:
        args.archive.unlink()
        print(f"deleted {args.archive}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
