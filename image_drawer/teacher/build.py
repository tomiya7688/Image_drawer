"""教師の描画を画像ごとに保存しながら並列に実行する。停止と再開に対応する。

- 停止: 保存先の control.json に stop を書く（CLI・GUI・別プロセスのどれからでもよい）。
  新規の投入を止め、実行中の画像を終えてから止まる。保存済みの画像は残る。
- 共通キューの協調中断: 環境変数 SHARED_QUEUE_PREEMPT_FILE のファイルが存在すれば同じく止まる
  （終了コード75）。キューのコードは import しない。環境変数の規約だけを読む。
- 再開: 同じコマンドをもう一度実行する。保存済みの画像（版が同じもの）は読み飛ばす。
- 結果の保存先は作業用フォルダで、リポジトリには入れない。
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

from image_drawer.dataset.normalize import load_normalized
from image_drawer.teacher.painter import TeacherPainter

# 描画結果に影響するファイルだけを版の指紋にする（GUI・CLI・保存処理を変えても、保存済みの結果は無効にしない）。
# 描画が依存するパスを増やしたら、ここへ足す（test_teacher_build.py が取りこぼしを検出する）。
PAINTER_FINGERPRINT_PATHS = (
    "image_drawer/teacher/__init__.py",
    "image_drawer/teacher/painter.py",
    "image_drawer/teacher/quantize.py",
    "image_drawer/drawing",
    "image_drawer/training/stroke_geometry.py",
    "image_drawer/dataset/normalize.py",
)
# 指紋を変える前（全パッケージを指紋にしていた版）の値。描画コードは変えていないため、この版で保存した結果を再利用する
LEGACY_PAINTER_VERSIONS = ("708597397c5dbf94",)

CONTROL_FILE = "control.json"
LOCK_FILE = "run.lock"
STATE_FILE = "state.json"
FAILED_FILE = "failed.jsonl"
ENV_PREEMPT_FILE = "SHARED_QUEUE_PREEMPT_FILE"
EXIT_COMPLETED = 0
EXIT_PREEMPTED = 75  # 共通キューの協調中断（キューが要求した）
EXIT_STOPPED = 3  # 利用者が停止した（CLI・GUI・API）


# {
#   責務: [ painter_version: 描画に関わるファイルの内容から版の指紋を作る ]
#   処理: [ 1: 指紋の対象パスを列挙して相対パス順に並べる 2: 相対パスと内容をSHA-256へ連結する 3: 先頭16文字に切る ]
#   引数: [ root: リポジトリの場所 ]
#   戻り値: [ version: 16文字の16進の指紋 ]
# }
def painter_version(root: Path) -> str:
    digest = hashlib.sha256()
    for path in _fingerprint_files(root):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


# {
#   責務: [ _fingerprint_files: 指紋の対象になるPythonファイルを相対パス順に返す ]
#   引数: [ root: リポジトリの場所 ]
#   戻り値: [ files: 対象ファイルのリスト ]
# }
def _fingerprint_files(root: Path) -> list[Path]:
    files: set[Path] = set()
    for rel in PAINTER_FINGERPRINT_PATHS:
        target = root / rel
        if target.is_dir():
            files.update(target.rglob("*.py"))
        elif target.is_file():
            files.add(target)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


# {
#   責務: [ cache_key: 画像・解像度・版から保存名を作る ]
#   引数: [ image_bytes: 画像のバイト列, side: 解像度, version: 版 ]
#   戻り値: [ key: 保存名（SHA-256の先頭24文字）]
# }
def cache_key(image_bytes: bytes, side: int, version: str) -> str:
    digest = hashlib.sha256(image_bytes + f"|{side}|{version}".encode())
    return digest.hexdigest()[:24]


# {
#   責務: [ paint_one: 1枚の画像を教師で描き、保存して結果を返す。保存済みなら描かない ]
#   処理: [
#     1: 画像のバイト列から保存名を作る 2: 現在の版の保存名、または旧版の保存名があれば読み飛ばす
#     3: 無ければ正規化して描き、JSONを書く
#   ]
#   引数: [ job: (画像のパス, 解像度, 保存先, 版) ]
#   戻り値: [ record: key・path・cached・seconds を持つ辞書 ]
#   副作用: [ 保存先へJSONを書く（描いた場合のみ） ]
# }
def paint_one(job: tuple[str, int, str, str]) -> dict:
    path, side, out_dir, version = job
    data = Path(path).read_bytes()
    key = cache_key(data, side, version)
    target = Path(out_dir) / f"{key}.json"
    if target.exists():
        return {"key": key, "path": path, "cached": True, "seconds": 0.0}
    for legacy in LEGACY_PAINTER_VERSIONS:
        legacy_target = Path(out_dir) / f"{cache_key(data, side, legacy)}.json"
        if legacy_target.exists():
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
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)
    return {"key": key, "path": path, "cached": False, "seconds": seconds}


# {
#   責務: [ _safe_paint: 1枚の失敗で全体を止めないよう、例外を結果として返す ]
#   引数: [ job: paint_oneと同じ ]
#   戻り値: [ record: 成功時は保存内容、失敗時は path と error を持つ辞書 ]
# }
def _safe_paint(job: tuple[str, int, str, str]) -> dict:
    try:
        return paint_one(job)
    except Exception as exc:  # 長時間の生成で1枚の失敗が全体を止めないため
        return {"path": job[0], "error": f"{type(exc).__name__}: {exc}"}


# {
#   責務: [ stop_requested: 利用者の停止要求か、共通キューの協調中断要求が出ているかを返す ]
#   処理: [ 1: 保存先の control.json が stop なら停止 2: 環境変数の要求ファイルがあれば中断 ]
#   引数: [ out: 保存先 ]
#   戻り値: [ reason: "user" / "queue" / None（要求なし） ]
# }
def stop_requested(out: Path) -> str | None:
    control = _read_json(out / CONTROL_FILE)
    if control and control.get("command") == "stop":
        return "user"
    preempt = os.environ.get(ENV_PREEMPT_FILE)
    if preempt and os.path.exists(preempt):
        return "queue"
    return None


# {
#   責務: [ request_stop: 保存先の実行に停止を要求する（実行中のプロセスが次の投入前に見る） ]
#   引数: [ out: 保存先 ]
#   戻り値: [ なし ]
#   副作用: [ 保存先へ control.json を書く ]
# }
def request_stop(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / CONTROL_FILE).write_text(json.dumps({"command": "stop"}), encoding="utf-8")


# {
#   責務: [ run_batch: 画像の並びを描き、停止要求が出たら新規の投入を止めて終える ]
#   処理: [
#     1: 同時に投入する数を workers の2倍に抑え、完了したものから次を投入する
#     2: 停止要求が出たら新規の投入を止め、実行中の分だけ終えてから止まる
#     3: 進捗を emit へ渡す
#   ]
#   引数: [ jobs: (画像のパス, 解像度, 保存先, 版) の並び, workers: 同時実行数, out: 保存先, emit: 進捗の受け口 ]
#   戻り値: [ outcome: results・failed・remaining・stopped（停止の理由、無ければNone） ]
#   副作用: [ 保存先へ画像ごとのJSONを書く ]
# }
def run_batch(
    jobs: list[tuple[str, int, str, str]],
    workers: int,
    out: Path,
    emit: Callable[[dict], None],
) -> dict:
    results: list[dict] = []
    failed: list[dict] = []
    stopped: str | None = None
    pending: Iterator = iter(jobs)
    window = max(1, workers) * 2
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(_safe_paint, job): job for job in _take(pending, window)}
        while futures:
            finished, _ = wait(futures, return_when=FIRST_COMPLETED)
            for fut in finished:
                futures.pop(fut)
                record = fut.result()
                (failed if "error" in record else results).append(record)
                emit({"event": "progress", "done": len(results) + len(failed), "total": len(jobs)})
                if stopped is None:
                    stopped = stop_requested(out)
                    if stopped:
                        emit({"event": "stop_requested", "reason": stopped})
                if stopped is None:
                    for job in _take(pending, 1):
                        futures[pool.submit(_safe_paint, job)] = job
    remaining = len(jobs) - len(results) - len(failed)
    return {"results": results, "failed": failed, "remaining": remaining, "stopped": stopped}


# {
#   責務: [ _take: イテレータから最大n件だけ取り出す ]
#   引数: [ it: 画像の並びのイテレータ, n: 取り出す数 ]
#   戻り値: [ items: 取り出した要素のリスト ]
# }
def _take(it: Iterable, n: int) -> list:
    out = []
    for _ in range(n):
        try:
            out.append(next(it))
        except StopIteration:
            break
    return out


# {
#   責務: [ execute: 1回分の描画を実行し、状態と失敗一覧を保存先へ書く ]
#   処理: [
#     1: 前回の停止要求を消す（再開＝同じコマンドの再実行を妨げない） 2: 描画する 3: 状態・失敗一覧・要約を書く
#   ]
#   引数: [ paths: 画像のパス, side: 解像度, out: 保存先, workers: 同時実行数, limit: 件数の上限（0は全件）, emit: 進捗の受け口 ]
#   戻り値: [ code: 0=完了、3=利用者が停止、75=共通キューの協調中断 ]
#   副作用: [ 保存先へ control.json（削除）・state.json・failed.jsonl を書く ]
# }
def execute(
    paths: Sequence[str],
    side: int,
    out: Path,
    workers: int,
    limit: int,
    emit: Callable[[dict], None],
) -> int:
    root = Path(__file__).resolve().parents[2]
    version = painter_version(root)
    out.mkdir(parents=True, exist_ok=True)
    # 同じ保存先で二つ目の実行を始めると、動いている実行の停止要求を消してしまうため、排他で止める
    lock = out / LOCK_FILE
    _acquire_lock(lock)
    try:
        return _execute_locked(paths, side, out, workers, limit, emit, version)
    finally:
        lock.unlink(missing_ok=True)


# {
#   責務: [ _acquire_lock: 保存先の排他ロックを取る。持ち主のプロセスが死んでいれば残ったロックを外して取り直す ]
#   処理: [ 1: O_EXCLで作る 2: 既にあれば中のPIDが生きているか確かめる 3: 死んでいれば外して1回だけ取り直す ]
#   引数: [ lock: ロックファイルのパス ]
#   戻り値: [ なし ]
#   副作用: [ ロックファイルを作る。古いロックは削除する ]
#   エラー: [ RuntimeError: 生きている別の実行がある ]
# }
def _acquire_lock(lock: Path) -> None:
    for attempt in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            owner = _read_lock_pid(lock)
            if attempt == 0 and owner is not None and not _pid_alive(owner):
                lock.unlink(missing_ok=True)  # 異常終了で残ったロックなので外す
                continue
            raise RuntimeError(
                f"同じ保存先で別の実行が動いています（{lock}、PID {owner}）"
            ) from None
        try:
            os.write(fd, str(os.getpid()).encode("ascii"))
        except BaseException:
            os.close(fd)
            lock.unlink(missing_ok=True)
            raise
        os.close(fd)
        return
    raise RuntimeError(f"ロックを取れませんでした: {lock}")


# {
#   責務: [ _read_lock_pid: ロックファイルに書かれたPIDを読む ]
#   引数: [ lock: ロックファイルのパス ]
#   戻り値: [ pid: 読めればPID、読めなければNone ]
# }
def _read_lock_pid(lock: Path) -> int | None:
    try:
        return int(lock.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None


# {
#   責務: [ _pid_alive: 指定のPIDのプロセスが今も動いているかを返す ]
#   処理: [ 1: Windowsは OpenProcess と終了コードで確かめる 2: それ以外は signal 0 で確かめる ]
#   引数: [ pid: 確かめるPID ]
#   戻り値: [ alive: 動いていればTrue ]
#   補足: [ Windowsの os.kill(pid, 0) は Ctrl+C を送るため使わない ]
# }
def _pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# {
#   責務: [ _execute_locked: 排他を取った後の描画の本体を行う ]
#   処理: [ 1: 停止要求を消す 2: 状態を記録する 3: 描画し結果と終了コードを返す ]
#   引数: [ paths: 画像パス, side: 解像度, out: 保存先, workers: 同時実行数, limit: 件数上限, emit: 進捗の送り先, version: 版 ]
#   戻り値: [ code: 終了コード ]
#   副作用: [ 保存先の control.json・state.json・failed.jsonl を書く ]
# }
def _execute_locked(
    paths: Sequence[str],
    side: int,
    out: Path,
    workers: int,
    limit: int,
    emit: Callable[[dict], None],
    version: str,
) -> int:
    (out / CONTROL_FILE).unlink(missing_ok=True)
    if limit:
        paths = list(paths)[:limit]
    jobs = [(p, side, str(out), version) for p in paths]
    _write_json(out / STATE_FILE, {"state": "running", "pid": os.getpid(), "images": len(jobs)})
    emit({"event": "start", "images": len(jobs), "version": version})
    start = time.perf_counter()
    outcome = run_batch(jobs, workers, out, emit)
    wall = time.perf_counter() - start
    with (out / FAILED_FILE).open("w", encoding="utf-8") as fh:
        for r in outcome["failed"]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = build_summary(outcome, side, version, workers, wall)
    state = "stopped" if outcome["stopped"] else "completed"
    _write_json(out / STATE_FILE, {"state": state, **summary})
    emit({"event": "summary", **summary})
    if outcome["stopped"] == "queue":
        return EXIT_PREEMPTED
    if outcome["stopped"] == "user":
        return EXIT_STOPPED
    return EXIT_COMPLETED


# {
#   責務: [ build_summary: 実行結果を要約の辞書にする ]
#   引数: [ outcome: run_batch の戻り値, side: 解像度, version: 版, workers: 同時実行数, wall: 実行秒 ]
#   戻り値: [ summary: 要約の辞書 ]
# }
def build_summary(outcome: dict, side: int, version: str, workers: int, wall: float) -> dict:
    results, failed = outcome["results"], outcome["failed"]
    made = [r for r in results if not r["cached"]]
    return {
        "done": len(results) + len(failed),
        "failed": len(failed),
        "failed_examples": [f"{r['path']}: {r['error']}" for r in failed[:5]],
        "made": len(made),
        "cached": len(results) - len(made),
        "remaining": outcome["remaining"],
        "stopped": outcome["stopped"],
        "workers": workers,
        "side": side,
        "version": version,
        "wall_seconds": round(wall, 2),
        "mean_seconds_per_made_image": round(sum(r["seconds"] for r in made) / len(made), 2)
        if made
        else None,
    }


# {
#   責務: [ status: 保存先の状態（件数・停止要求・実行の状態）を返す。描画はしない ]
#   引数: [ out: 保存先 ]
#   戻り値: [ status: state・made・failed・stop_requested の辞書 ]
# }
def status(out: Path) -> dict:
    made = sum(1 for p in out.glob("*.json") if _is_cache_name(p.stem)) if out.exists() else 0
    failed_file = out / FAILED_FILE
    failed = sum(1 for _ in failed_file.open(encoding="utf-8")) if failed_file.exists() else 0
    state = _read_json(out / STATE_FILE) or {}
    control = _read_json(out / CONTROL_FILE) or {}
    return {
        "state": state.get("state", "none"),
        "made": made,
        "failed": failed,
        "stop_requested": control.get("command") == "stop",
    }


# {
#   責務: [ serve_api: 標準入力の1行1命令のJSONを処理し、結果をJSON行で標準出力へ返す ]
#   処理: [ 1: run は描画、status は状態、stop は停止要求、quit で終える 2: 不正なJSONや未知の命令は error を返して続ける ]
#   戻り値: [ code: 0 ]
#   副作用: [ 標準出力へJSON行を書く ]
# }
def serve_api() -> int:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit_line({"event": "error", "message": f"invalid json: {exc}"})
            continue
        cmd = req.get("cmd") if isinstance(req, dict) else None
        if cmd == "quit":
            break
        try:
            _dispatch_api(cmd, req)
        except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
            # 1件の命令の失敗で API 全体を落とさず、理由を error として返して続ける
            _emit_line({"event": "error", "cmd": cmd, "message": f"{type(exc).__name__}: {exc}"})
    return 0


# {
#   責務: [ _dispatch_api: 命令1件を実行し、結果をJSON行で出す ]
#   処理: [ 1: run は描画を行う 2: status は件数を返す 3: stop は停止を書く 4: 未知の命令は error を返す ]
#   引数: [ cmd: 命令名, req: 命令の辞書 ]
#   戻り値: [ なし ]
#   エラー: [ KeyError など: 必須の値が無い、型が違う、実行できない ]
# }
def _dispatch_api(cmd: object, req: dict) -> None:
    if cmd == "run":
        _emit_line(_api_run(req))
    elif cmd == "status":
        _emit_line({"event": "status", **status(Path(req["out"]))})
    elif cmd == "stop":
        request_stop(Path(req["out"]))
        _emit_line({"event": "stop_requested"})
    else:
        _emit_line({"event": "error", "message": f"unknown cmd: {cmd}"})


# {
#   責務: [ _api_run: JSON命令の run を1回分の描画として実行する ]
#   引数: [ req: {"list","out","side","workers","limit"} を持つ辞書 ]
#   戻り値: [ result: {"event":"run","code":終了コード} と要約 ]
# }
def _api_run(req: dict) -> dict:
    paths = _read_list(Path(req["list"]))
    events: list[dict] = []
    code = execute(
        paths,
        int(req.get("side", 128)),
        Path(req["out"]),
        int(req.get("workers", 1)),
        int(req.get("limit", 0)),
        events.append,
    )
    summary = next((e for e in reversed(events) if e.get("event") == "summary"), {})
    return {"event": "run", "code": code, "summary": summary}


# {
#   責務: [ main: 描画の実行・停止・状態確認を行う。--api のときは標準入出力のJSON APIとして動く ]
#   処理: [ 1: 引数を読む 2: build/stop/status/api のどれかへ振り分ける ]
#   引数: [ argv: 引数（省略時は実行の引数）]
#   戻り値: [ code: 終了コード（0=完了、3=利用者が停止、75=キューの協調中断）]
# }
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    build = commands.add_parser("build", help="描画を実行する（同じ命令の再実行は再開）")
    _add_source_args(build)
    build.add_argument("--side", type=int, default=128)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--workers", type=int, default=1)
    build.add_argument("--limit", type=int, default=0, help="0なら全件")
    stop = commands.add_parser("stop", help="実行中の描画に停止を要求する（保存済みは残る）")
    stop.add_argument("--out", type=Path, required=True)
    st = commands.add_parser("status", help="保存先の状態を表示する")
    st.add_argument("--out", type=Path, required=True)
    commands.add_parser("api", help="標準入出力のJSON APIとして動く")
    # 旧: 引数なしの --list / --images を直接渡す呼び出し（共通キューの既存の命令）を受ける
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0].startswith("--"):
        argv = ["build", *argv]
    args = parser.parse_args(argv)
    if args.command == "api":
        return serve_api()
    if args.command == "stop":
        request_stop(args.out)
        print(json.dumps({"event": "stop_requested", "out": str(args.out)}, ensure_ascii=False))
        return 0
    if args.command == "status":
        print(json.dumps({"event": "status", **status(args.out)}, ensure_ascii=False))
        return 0
    if args.command == "build":
        if not args.images and args.list is None:
            parser.error("--images か --list のどちらかを指定してください")
        paths = _read_list(args.list) if args.list is not None else sorted(glob.glob(args.images))
        return execute(paths, args.side, args.out, args.workers, args.limit, _print_event)
    parser.print_help()
    return 2


# {
#   責務: [ _add_source_args: 画像の指定方法（globかリストファイル）を引数に足す ]
#   引数: [ parser: 対象のサブコマンド ]
#   戻り値: [ なし ]
# }
def _add_source_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--images", default="", help="画像のglob")
    parser.add_argument("--list", type=Path, default=None, help="画像パスを1行ずつ書いたファイル")


# {
#   責務: [ _read_list: 画像パスの一覧ファイルを読む ]
#   引数: [ path: 一覧ファイル ]
#   戻り値: [ paths: 空行を除いたパスのリスト ]
# }
def _read_list(path: Path) -> list[str]:
    return [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# {
#   責務: [ _print_event: 進捗・要約を1行のJSONとして標準出力へ出す ]
#   引数: [ event: 出力する辞書 ]
#   戻り値: [ なし ]
# }
def _print_event(event: dict) -> None:
    print(json.dumps(event, ensure_ascii=False), flush=True)


# {
#   責務: [ _emit_line: JSON APIの応答を1行で標準出力へ書く ]
#   引数: [ obj: 応答の辞書 ]
#   戻り値: [ なし ]
# }
def _emit_line(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


# {
#   責務: [ _is_cache_name: 保存名（SHA-256の先頭24文字の16進）かを判定する。状態ファイルと区別する ]
#   引数: [ stem: 拡張子を除いた名前 ]
#   戻り値: [ ok: 保存名ならTrue ]
# }
def _is_cache_name(stem: str) -> bool:
    return len(stem) == 24 and all(c in "0123456789abcdef" for c in stem)


# {
#   責務: [ _read_json: JSONファイルを読む。無い・壊れている場合は None を返す ]
#   引数: [ path: 対象のファイル ]
#   戻り値: [ data: 読めた辞書、またはNone ]
# }
def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# {
#   責務: [ _write_json: JSONを一時ファイル経由で書く（読み手が途中の内容を見ないように） ]
#   引数: [ path: 書く先, data: 書く辞書 ]
#   戻り値: [ なし ]
# }
def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


if __name__ == "__main__":
    raise SystemExit(main())
