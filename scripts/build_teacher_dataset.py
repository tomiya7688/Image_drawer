"""実画像から教師の描画列を並列に作り、画像ごとに結果を保存する開発用スクリプト。

同じ画像・同じ解像度・同じ教師のコードなら、保存済みの結果を読むだけにする。
保存先は作業用フォルダで、リポジトリには入れない。
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from image_drawer.dataset.normalize import load_normalized
from image_drawer.teacher import TeacherPainter

# 教師の描画が依存するパッケージ。配下のどのPythonファイルが変わっても保存結果を作り直す
# （描画の依存先は多いため、一部だけを指紋にすると古い結果を読むおそれがあるため）。
PAINTER_PACKAGE = "image_drawer"


# {
#   責務: [ painter_version: 描画に関わるパッケージの全Pythonファイルの内容から版の指紋を作る ]
#   処理: [ 1: 配下の.pyを相対パス順に並べる 2: 相対パスと内容を連結してSHA-256を作る 3: 先頭16文字に切る ]
#   引数: [ root: リポジトリの場所 ]
#   戻り値: [ version: 16文字の16進の指紋 ]
# }
def painter_version(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted((root / PAINTER_PACKAGE).rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


# {
#   責務: [ cache_key: 画像・解像度・教師の版から保存名を作る ]
#   引数: [ image_bytes: 画像のバイト列, side: 解像度, version: 教師の版 ]
#   戻り値: [ key: 保存名（SHA-256の先頭24文字）]
# }
def cache_key(image_bytes: bytes, side: int, version: str) -> str:
    digest = hashlib.sha256(image_bytes + f"|{side}|{version}".encode())
    return digest.hexdigest()[:24]


# {
#   責務: [ paint_one: 1枚の画像を教師で描き、描画列と時間を返す ]
#   処理: [ 1: 画像を読む 2: 教師で描く 3: 描画列を整数の並びへ変換 ]
#   引数: [ job: (画像のパス, 解像度, 保存先, 版) ]
#   戻り値: [ record: 保存する内容（描画列・最終画像のSHA-256・秒数） ]
#   副作用: [ 保存先へJSONを書く ]
# }
def paint_one(job: tuple[str, int, str, str]) -> dict:
    path, side, out_dir, version = job
    data = Path(path).read_bytes()
    key = cache_key(data, side, version)
    target = Path(out_dir) / f"{key}.json"
    if target.exists():
        return {"key": key, "path": path, "cached": True, "seconds": 0.0}
    # 読込は正規化と同じ経路（EXIF回転・透明の白合成・静止画のみ・HEICを含む）
    image = load_normalized(Path(path))
    start = time.perf_counter()
    result = TeacherPainter(side).paint(image)
    seconds = time.perf_counter() - start
    record = {
        "key": key,
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "side": side,
        "version": version,
        "actions": [[action.type, action.payload] for action in result.actions],
        "final_sha256": hashlib.sha256(result.image.tobytes()).hexdigest(),
        "seconds": seconds,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return {"key": key, "path": path, "cached": False, "seconds": seconds}


# {
#   責務: [ _safe_paint: 1枚の失敗で全体を止めないよう、例外を結果として返す ]
#   処理: [ 1: paint_oneを呼ぶ 2: 例外があれば経路と理由を返す ]
#   引数: [ job: paint_oneと同じ ]
#   戻り値: [ record: 成功時は保存内容、失敗時は path と error を持つ辞書 ]
# }
def _safe_paint(job: tuple[str, int, str, str]) -> dict:
    try:
        return paint_one(job)
    except Exception as exc:  # 長時間の生成で1枚の失敗が全体を止めないため
        return {"path": job[0], "error": f"{type(exc).__name__}: {exc}"}


# {
#   責務: [ main: 画像を並列に描き、結果の要約を表示する ]
#   処理: [ 1: 画像を並べる 2: プロセスで描く 3: 時間と件数を集計する ]
#   引数: [ argv: 引数（省略時は実行の引数）]
#   戻り値: [ code: 終了コード ]
# }
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", default="", help="画像のglob")
    parser.add_argument(
        "--list", type=Path, default=None, help="画像パスを1行ずつ書いたファイル（globの代わり）"
    )
    parser.add_argument("--side", type=int, default=128)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0, help="0なら全件")
    args = parser.parse_args(argv)
    if not args.images and args.list is None:
        parser.error("--images か --list のどちらかを指定してください")
    root = Path(__file__).resolve().parents[1]
    version = painter_version(root)
    if args.list is not None:
        paths = [
            line for line in args.list.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    else:
        paths = sorted(glob.glob(args.images))
    if args.limit:
        paths = paths[: args.limit]
    jobs = [(p, args.side, str(args.out), version) for p in paths]
    start = time.perf_counter()
    if args.workers <= 1:
        results = [_safe_paint(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_safe_paint, jobs))
    wall = time.perf_counter() - start
    failed = [r for r in results if "error" in r]
    results = [r for r in results if "error" not in r]
    args.out.mkdir(parents=True, exist_ok=True)
    # 失敗した画像の一覧は、後で原因を確認できるよう保存先に残す
    with (args.out / "failed.jsonl").open("w", encoding="utf-8") as fh:
        for r in failed:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    made = [r for r in results if not r["cached"]]
    summary = {
        "images": len(results) + len(failed),
        "failed": len(failed),
        "failed_examples": [f"{r['path']}: {r['error']}" for r in failed[:5]],
        "made": len(made),
        "cached": len(results) - len(made),
        "workers": args.workers,
        "side": args.side,
        "version": version,
        "wall_seconds": round(wall, 2),
        "mean_seconds_per_made_image": round(sum(r["seconds"] for r in made) / len(made), 2)
        if made
        else None,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
