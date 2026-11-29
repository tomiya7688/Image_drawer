"""pixivのランキングから学習・テスト用の画像を取得する開発用スクリプト。

保存先は `data/pixiv/` (Git管理外)。画像とは別に `index.jsonl` へ出典を記録する。
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

WEBP_QUALITY = 85

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"
REFERER = "https://www.pixiv.net/"


# {"責務": "指定URLの本文を取得する", "引数": "url: 取得先", "戻り値": "本文のbytes", "エラー": "通信失敗時はurllibの例外"}
def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": REFERER})
    with urllib.request.urlopen(req, timeout=30) as res:
        return res.read()


# {"責務": "ランキング1ページ分の作品情報を取得する", "引数": "mode: daily等, page: ページ番号", "戻り値": "作品dictのリスト", "エラー": "通信失敗時は空リスト"}
def fetch_ranking_page(mode: str, page: int) -> list[dict]:
    url = f"https://www.pixiv.net/ranking.php?mode={mode}&content=illust&format=json&p={page}"
    try:
        return json.loads(_get(url)).get("contents", [])
    except Exception as exc:  # 末尾ページや一時的な拒否は打ち切りとして扱う
        print(f"ranking {mode} p{page}: {exc}", file=sys.stderr)
        return []


# {"責務": "全年齢向けの単独イラストだけを残す", "引数": "item: ランキングの1件", "戻り値": "取得対象ならTrue"}
def is_target(item: dict) -> bool:
    content_type = item.get("illust_content_type", {})
    return (
        item.get("illust_type") == "0"
        and item.get("illust_page_count") == "1"
        and not content_type.get("sexual")
        and not content_type.get("lo")
        and not content_type.get("grotesque")
        and "R-18" not in item.get("tags", [])
    )


# {"責務": "サムネイルURLを1200px幅のmaster画像URLへ変換する", "引数": "thumb: ランキングのurl", "戻り値": "master画像URL"}
def master_url(thumb: str) -> str:
    return "https://i.pximg.net/img-master/" + thumb.split("/img-master/")[1]


# {"責務": "画像bytesを非可逆webpへ変換する", "引数": "data: 元画像のbytes", "戻り値": "webpのbytes", "エラー": "画像として読めない場合はPILの例外"}
def to_webp(data: bytes) -> bytes:
    with Image.open(io.BytesIO(data)) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "WEBP", quality=WEBP_QUALITY, method=6)
        return buf.getvalue()


# {"責務": "取得済みのjpg/pngをwebpへ変換し、indexのfile欄も更新する", "引数": "out: 保存ルート", "副作用": "元画像を削除しindex.jsonlを書き換える"}
def convert_existing(out: Path) -> None:
    img_dir, index = out / "images", out / "index.jsonl"
    for old in [p for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]:
        old.with_suffix(".webp").write_bytes(to_webp(old.read_bytes()))
        old.unlink()
    if index.exists():
        rows = [json.loads(line) for line in index.read_text("utf-8").splitlines() if line]
        for row in rows:
            row["file"] = Path(row["file"]).with_suffix(".webp").name
        index.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8")


# {"責務": "ランキングを巡回して画像を保存する", "引数": "args: コマンドライン引数", "戻り値": "終了コード", "副作用": "画像とindex.jsonlを書き込む"}
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/pixiv"))
    ap.add_argument("--modes", default="daily,weekly,monthly")
    ap.add_argument("--max", type=int, default=300, help="取得する最大枚数")
    ap.add_argument("--pages", type=int, default=10, help="モードごとの最大ページ数(1ページ50件)")
    ap.add_argument("--delay", type=float, default=3.0, help="リクエスト間隔(秒)")
    args = ap.parse_args(argv)

    img_dir = args.out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    convert_existing(args.out)
    index = args.out / "index.jsonl"
    seen = set()
    if index.exists():
        seen = {
            json.loads(line)["illust_id"] for line in index.read_text("utf-8").splitlines() if line
        }
    saved = 0
    with index.open("a", encoding="utf-8") as idx:
        for mode in args.modes.split(","):
            for page in range(1, args.pages + 1):
                items = fetch_ranking_page(mode, page)
                if not items:
                    break
                time.sleep(args.delay)
                for item in filter(is_target, items):
                    iid = str(item["illust_id"])
                    if iid in seen:
                        continue
                    url = master_url(item["url"])
                    try:
                        data = _get(url)
                    except Exception as exc:
                        print(f"skip {iid}: {exc}", file=sys.stderr)
                        continue
                    path = img_dir / f"{iid}.webp"
                    try:
                        path.write_bytes(to_webp(data))
                    except Exception as exc:
                        print(f"skip {iid}: {exc}", file=sys.stderr)
                        continue
                    meta = {
                        k: item.get(k)
                        for k in ("illust_id", "title", "tags", "user_name", "width", "height")
                    }
                    meta.update(file=path.name, mode=mode)
                    idx.write(json.dumps(meta, ensure_ascii=False) + "\n")
                    idx.flush()
                    seen.add(iid)
                    saved += 1
                    time.sleep(args.delay)
                    if saved >= args.max:
                        print(f"saved {saved}")
                        return 0
    print(f"saved {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
