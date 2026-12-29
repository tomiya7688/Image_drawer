"""教師の描画を画像ごとに保存しながら並列に実行する。停止と再開に対応する。

- 停止: 保存先の control-<実行ID>.json に stop を書く（CLI・GUI・別プロセスのどれからでもよい）。
  実行IDごとに宛先が分かれるので、前の実行向けの要求は今の実行に効かず、今の実行向けの要求は消えない。
  未着手の画像の投入を取り消し、実行中の画像を終えてから止まる。保存済みの画像は残る。
- 共通キューの協調中断: 環境変数 SHARED_QUEUE_PREEMPT_FILE のファイルが存在すれば同じく止まる
  （終了コード75）。利用者の停止要求より先に判定する。キューのコードは import しない。環境変数の規約だけを読む。
- 再開: 同じコマンドをもう一度実行する。保存済みの画像（版が同じもの）は読み飛ばす。
- 結果の保存先は作業用フォルダで、リポジトリには入れない。
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import glob
import hashlib
import json
import math
import os
import sys
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

from image_drawer.dataset.normalize import load_normalized
from image_drawer.storage.report import TEACHER_OUTPUT_KIND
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
# 指紋の対象に入れる描画用データ（Engine の default_catalog と StageController が実際に読むJSON）
PAINTER_FINGERPRINT_DATA_GLOBS = ("image_drawer/drawing/data/*.json",)
# 旧版の保存結果を再利用してよい組合せ（旧版 -> その旧版と描画結果が同じと確かめた現在版）。
# 現在版がここに無ければ旧版の結果は使わず描き直す。描画コード・描画用JSONを変えて版が変わったら、組合せは自然に外れる。
LEGACY_PAINTER_VERSIONS: dict[str, tuple[str, ...]] = {
    # 全パッケージを指紋にしていた版
    "708597397c5dbf94": ("826847b07d02aaf9",),
    # Pythonファイルだけを指紋にしていた版（描画用JSONを指紋へ入れる前）
    "50ddcd8ebdb90fab": ("826847b07d02aaf9",),
}

CONTROL_PREFIX = "control-"  # 停止要求のファイル名は control-<実行ID>.json
LOCK_FILE = "run.lock"
STATE_FILE = "state.json"
FAILED_FILE = "failed.jsonl"
ENV_PREEMPT_FILE = "SHARED_QUEUE_PREEMPT_FILE"
EXIT_COMPLETED = 0
EXIT_FAILED = 1  # 1枚も保存できず、失敗だけが残った
EXIT_PREEMPTED = 75  # 共通キューの協調中断（キューが要求した）
EXIT_STOPPED = 3  # 利用者が停止した（CLI・GUI・API）
_EMIT_LOCK = threading.Lock()  # JSON APIの出力行を直列にする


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
#   責務: [ _fingerprint_files: 指紋の対象になるPythonファイルと描画用JSONを相対パス順に返す ]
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
    for pattern in PAINTER_FINGERPRINT_DATA_GLOBS:
        files.update(p for p in root.glob(pattern) if p.is_file())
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
#   副作用: [ 保存先へJSONを書く（描いた場合のみ。一意な一時ファイル経由） ]
# }
def paint_one(job: tuple[str, int, str, str]) -> dict:
    path, side, out_dir, version = job
    data = Path(path).read_bytes()
    key = cache_key(data, side, version)
    target = Path(out_dir) / f"{key}.json"
    if target.exists():
        return {"key": key, "path": path, "cached": True, "seconds": 0.0}
    for legacy, compatible in LEGACY_PAINTER_VERSIONS.items():
        if version not in compatible:
            continue  # この旧版と現在版の互換が確かめられていないので、再利用しない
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
    _write_json(target, record)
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
#   責務: [ control_path: 指定の実行に向けた停止要求のファイルの場所を返す ]
#   処理: [ 1: 実行IDをファイル名へ入れる 2: 実行IDが無ければ none とする ]
#   引数: [ out: 保存先, run_id: 実行ID（実行が無い・不明ならNone）]
#   戻り値: [ path: control-<実行ID>.json の場所 ]
# }
def control_path(out: Path, run_id: str | None) -> Path:
    return out / f"{CONTROL_PREFIX}{run_id or 'none'}.json"


# {
#   責務: [ _control_targets: 指定の実行に向けた停止要求があるかを返す ]
#   処理: [ 1: その実行ID専用のファイルだけを読む 2: command が stop か確かめる ]
#   引数: [ out: 保存先, run_id: 実行ID（実行が無い・不明ならNone）]
#   戻り値: [ ok: 停止要求があればTrue ]
#   補足: [ 実行IDごとに宛先が別なので、前の実行の要求で今の要求を上書きしない。新しい実行は自分のIDの要求だけを見る ]
# }
def _control_targets(out: Path, run_id: str | None) -> bool:
    control = _read_json(control_path(out, run_id))
    return bool(control) and control.get("command") == "stop"


# {
#   責務: [ stop_requested: 共通キューの協調中断要求か、利用者の停止要求が出ているかを返す ]
#   処理: [ 1: 環境変数の要求ファイルがあれば中断（利用者の要求より先） 2: この実行（run_id）向けの停止要求があれば停止 ]
#   引数: [ out: 保存先, run_id: この実行のID（省略時はNone）]
#   戻り値: [ reason: "queue" / "user" / None（要求なし） ]
# }
def stop_requested(out: Path, run_id: str | None = None) -> str | None:
    preempt = os.environ.get(ENV_PREEMPT_FILE)
    if preempt and os.path.exists(preempt):
        return "queue"
    if _control_targets(out, run_id):
        return "user"
    return None


# {
#   責務: [ request_stop: 保存先の実行に停止を要求する（実行中のプロセスが次の投入前に見る） ]
#   処理: [ 1: 実行IDの指定が無ければ state.json から今見える実行IDを読む（文字列以外は不明として扱う） 2: その実行ID専用の control ファイルを原子的に公開する ]
#   引数: [ out: 保存先, run_id: 停止を届ける実行ID（開始時に得たものを渡すと別の実行へ届かない。省略時は state.json の値） ]
#   戻り値: [ なし ]
#   副作用: [ 保存先へ control-<実行ID>.json を書く（一意な一時ファイルへ書いてから置換） ]
# }
def request_stop(out: Path, run_id: str | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if run_id is None:
        run_id = _state_run_id(_read_json(out / STATE_FILE))
    _write_json(control_path(out, run_id), {"command": "stop", "run_id": run_id})


# {
#   責務: [ run_batch: 画像の並びを描き、停止要求が出たら未着手の投入を取り消して終える ]
#   処理: [
#     0: 最初の投入の前に停止・中断要求を確かめ、出ていれば何も投入しない 1: 同時に投入する数を workers に抑え、完了したものから次を投入する
#     2: 停止要求が出たら新規の投入を止め、投入済みで未着手の画像を取り消し、実行中の分だけ終えてから止まる
#     3: 進捗を emit へ渡す
#   ]
#   引数: [ jobs: (画像のパス, 解像度, 保存先, 版) の並び, workers: 同時実行数, out: 保存先, emit: 進捗の受け口, run_id: 停止要求の宛先を決める実行ID ]
#   戻り値: [ outcome: results・failed・remaining・stopped（停止の理由、無ければNone） ]
#   副作用: [ 保存先へ画像ごとのJSONを書く ]
# }
def run_batch(
    jobs: list[tuple[str, int, str, str]],
    workers: int,
    out: Path,
    emit: Callable[[dict], None],
    run_id: str | None = None,
) -> dict:
    results: list[dict] = []
    failed: list[dict] = []
    stopped: str | None = stop_requested(out, run_id)  # 最初の投入の前にも確かめる
    if stopped:
        emit({"event": "stop_requested", "reason": stopped})
    pending: Iterator = iter(jobs)
    # 実行中の数だけを投入する。先に積むと、停止しても未着手の画像が待たされるため
    window = max(1, workers)
    with ProcessPoolExecutor(max_workers=window) as pool:
        futures = (
            {}
            if stopped
            else {pool.submit(_safe_paint, job): job for job in _take(pending, window)}
        )
        while futures:
            finished, _ = wait(futures, return_when=FIRST_COMPLETED)
            for fut in finished:
                futures.pop(fut)
                record = fut.result()
                (failed if "error" in record else results).append(record)
                emit({"event": "progress", "done": len(results) + len(failed), "total": len(jobs)})
            if stopped != "queue":
                # 利用者の停止の待ち中に届いたキュー中断も、完了のたびに確かめて 75 を優先する
                reason = stop_requested(out, run_id)
                if reason and reason != stopped:
                    stopped = reason
                    emit({"event": "stop_requested", "reason": stopped})
            if stopped:
                for fut in list(futures):
                    if fut.cancel():  # まだ着手していない投入を取り消す
                        futures.pop(fut)
            else:
                for job in _take(pending, window - len(futures)):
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
#   責務: [ RunHandle: begin_run が確定した1回分の実行の情報（ロック・実行ID・描画の仕事）を持つ ]
#   フィールド: [ out: 保存先, side: 解像度, workers: 同時実行数, version: 版, run_id: 実行ID, lock: ロックの場所, token: ロックの所有者ID, jobs: 描画の仕事 ]
# }
@dataclasses.dataclass
class RunHandle:
    out: Path
    side: int
    workers: int
    version: str
    run_id: str
    lock: Path
    token: str
    jobs: list[tuple[str, int, str, str]]


# {
#   責務: [ begin_run: 1回分の実行を受理する。ロックと実行IDを同期的に確定し、開始の状態を公開する ]
#   処理: [
#     1: 排他ロックを取る（所有者の情報を書き終えてから公開する） 2: 新しい実行IDを決める
#     3: 開始の記録（state.json）を書く。以後に届く停止要求は、この実行IDの宛先へ書かれる
#     4: 他の実行ID向けの古い停止要求を消す
#   ]
#   引数: [ paths: 画像のパス, side: 解像度, out: 保存先, workers: 同時実行数, limit: 件数の上限（0は全件） ]
#   戻り値: [ handle: finish_run へ渡す実行の情報 ]
#   副作用: [ 保存先へ run.lock・state.json を書き、古い control-*.json を消す。失敗時はロックを外す ]
#   エラー: [ RuntimeError: 同じ保存先で別の実行が動いている、OSError: 保存先へ書けない ]
# }
def begin_run(paths: Sequence[str], side: int, out: Path, workers: int, limit: int) -> RunHandle:
    root = Path(__file__).resolve().parents[2]
    version = painter_version(root)
    out.mkdir(parents=True, exist_ok=True)
    # 同じ保存先で二つ目の実行を始めると、動いている実行の状態を壊すため、排他で止める
    lock = out / LOCK_FILE
    token = _acquire_lock(lock)
    try:
        if limit:
            paths = list(paths)[:limit]
        jobs = [(p, side, str(out), version) for p in paths]
        run_id = uuid.uuid4().hex
        # 開始の記録が世代の境界。これ以後の停止要求は、この実行ID専用の宛先へ書かれる
        _write_json(
            out / STATE_FILE,
            {
                "output_kind": TEACHER_OUTPUT_KIND,
                "state": "running",
                "run_id": run_id,
                "pid": os.getpid(),
                "images": len(jobs),
            },
        )
        _remove_other_controls(out, run_id)
    except BaseException:
        _release_lock(lock, token)
        raise
    return RunHandle(out, side, workers, version, run_id, lock, token, jobs)


# {
#   責務: [ _remove_other_controls: 他の実行ID向けの古い停止要求のファイルを消す ]
#   引数: [ out: 保存先, run_id: 今の実行ID（このIDのファイルは消さない） ]
#   戻り値: [ なし ]
#   副作用: [ 保存先の control-*.json を削除する（消せないものは無視する） ]
# }
def _remove_other_controls(out: Path, run_id: str) -> None:
    keep = control_path(out, run_id).name
    for path in out.glob(f"{CONTROL_PREFIX}*.json"):
        if path.name != keep:
            with contextlib.suppress(OSError):
                path.unlink()


# {
#   責務: [ execute: 1回分の描画を受理して実行し、状態と失敗一覧を保存先へ書く ]
#   処理: [ 1: begin_run で排他ロックと実行IDを確定する 2: finish_run で描画し、状態・失敗一覧・要約を書く ]
#   引数: [ paths: 画像のパス, side: 解像度, out: 保存先, workers: 同時実行数, limit: 件数の上限（0は全件）, emit: 進捗の受け口 ]
#   戻り値: [ code: 0=完了、1=1枚も保存できず失敗のみ、3=利用者が停止、75=共通キューの協調中断 ]
#   副作用: [ 保存先へ state.json・failed.jsonl を書く ]
# }
def execute(
    paths: Sequence[str],
    side: int,
    out: Path,
    workers: int,
    limit: int,
    emit: Callable[[dict], None],
) -> int:
    return finish_run(begin_run(paths, side, out, workers, limit), emit)


# {
#   責務: [ _lock_guard: ロックの取得・回収・解放を他の実行と直列にするOSのファイルロックを取る ]
#   処理: [ 1: run.lock.guard を開く 2: OSの排他ロック（Windowsは msvcrt、他は fcntl）を取れるまで短く待つ 3: 抜けたら解除する ]
#   引数: [ lock: ロックファイルのパス, timeout: 待つ秒数 ]
#   戻り値: [ なし（with で使う）]
#   エラー: [ TimeoutError: timeout 内に取れない ]
#   補足: [ OSのロックはプロセスが死ねば自動で外れるため、ガード自体は古くならない ]
# }
@contextlib.contextmanager
def _lock_guard(lock: Path, timeout: float = 10.0) -> Iterator[None]:
    fd = os.open(lock.with_name(lock.name + ".guard"), os.O_CREAT | os.O_RDWR)
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                _os_lock(fd)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"ロックのガードを取れません: {lock}") from None
                time.sleep(0.01)
        try:
            yield
        finally:
            _os_unlock(fd)
    finally:
        os.close(fd)


# {
#   責務: [ _os_lock: ファイルのOS排他ロックを待たずに試す ]
#   引数: [ fd: ファイル記述子 ]
#   戻り値: [ なし ]
#   エラー: [ OSError: 既に他が持っている ]
# }
def _os_lock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


# {
#   責務: [ _os_unlock: _os_lock で取ったロックを外す ]
#   引数: [ fd: ファイル記述子 ]
#   戻り値: [ なし ]
# }
def _os_unlock(fd: int) -> None:
    if os.name == "nt":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_UN)


# {
#   責務: [ _acquire_lock: 保存先の排他ロックを取る。持ち主のプロセスが死んでいれば残ったロックを外して取り直す ]
#   処理: [
#     1: ガードを取り、取得・回収を他の実行と直列にする 2: ロックが既にあれば中のPIDが生きているか確かめる
#     3: 死んでいれば外して1回だけ取り直す（ガードの中なので割り込まれない）
#     4: 所有者の情報を一時ファイルへ書き終えてから os.replace で公開する（空のロックを残さない）
#   ]
#   引数: [ lock: ロックファイルのパス ]
#   戻り値: [ token: 自分が作ったロックの所有者ID（解放時に照合する）]
#   副作用: [ ロックファイルを作る。古いロックは削除する ]
#   エラー: [ RuntimeError: 生きている別の実行がある ]
# }
def _acquire_lock(lock: Path) -> str:
    token = uuid.uuid4().hex
    with _lock_guard(lock):
        for attempt in range(2):
            if lock.exists():
                owner = _read_lock_pid(lock)
                if attempt == 0 and owner is not None and not _pid_alive(owner):
                    lock.unlink(missing_ok=True)  # 異常終了で残ったロックなので外す
                    continue
                raise RuntimeError(f"同じ保存先で別の実行が動いています（{lock}、PID {owner}）")
            # 途中で終了しても所有者の無いロックを残さないため、書き終えた内容を置換で公開する
            tmp = lock.with_name(f"{lock.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
            try:
                tmp.write_text(f"{os.getpid()}:{token}", encoding="ascii")
                os.replace(tmp, lock)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            return token
    raise RuntimeError(f"ロックを取れませんでした: {lock}")


# {
#   責務: [ _release_lock: 自分が作ったロックだけを消す ]
#   処理: [ 1: ガードを取る 2: ロックの所有者IDが自分のものなら削除、違えば（回収されて別の実行のものなら）何もしない ]
#   引数: [ lock: ロックファイルのパス, token: _acquire_lock が返した所有者ID ]
#   戻り値: [ released: ロックが無い・他の実行のものに替わっている・削除できた時はTrue。所有者を読めず外せなかった時はFalse ]
# }
def _release_lock(lock: Path, token: str) -> bool:
    with _lock_guard(lock):
        try:
            text = lock.read_text(encoding="ascii")
        except FileNotFoundError:
            return True  # 既に無い
        except OSError:
            return False  # 所有者を確かめられず、外せていない
        if text.split(":", 1)[-1].strip() == token:
            try:
                lock.unlink(missing_ok=True)
            except OSError:
                return False
        return True


# {
#   責務: [ _read_lock_pid: ロックファイルに書かれたPIDを読む ]
#   引数: [ lock: ロックファイルのパス ]
#   戻り値: [ pid: 読めればPID、読めなければNone ]
# }
def _read_lock_pid(lock: Path) -> int | None:
    try:
        return int(lock.read_text(encoding="ascii").split(":", 1)[0].strip())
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
#   責務: [ abort_run: 描画を始められなかった実行を後始末する（状態を error にしてロックを外す） ]
#   処理: [ 1: state.json を error にする（書けなくても続ける） 2: 自分のロックを外す（失敗しても例外にしない） ]
#   引数: [ handle: begin_run の結果, error: 失敗の理由（型名だけを記録する） ]
#   戻り値: [ なし ]
#   副作用: [ state.json を書き、run.lock を消す。running を残さない ]
# }
def abort_run(handle: RunHandle, error: BaseException) -> None:
    with contextlib.suppress(Exception):
        _write_json(
            handle.out / STATE_FILE,
            {
                "output_kind": TEACHER_OUTPUT_KIND,
                "state": "error",
                "run_id": handle.run_id,
                "error": type(error).__name__,
            },
        )
    with contextlib.suppress(Exception):
        _release_lock(handle.lock, handle.token)


# {
#   責務: [ finish_run: 受理済みの実行（begin_run の結果）を描画し、結果を保存先へ書いてロックを外す ]
#   処理: [
#     1: 開始イベントを出して描画する（ここまでの失敗は state を error にする） 2: failed.jsonl を書く（書けなければ state を error にして例外を伝える）
#     3: 状態・要約を書く 4: 画像を1枚も保存できず失敗だけなら 1、停止なら 3 / 75、それ以外は 0 を返す
#     5: 最後にロックを外す。外せなかった時は成功の 0 を返さず 1 にする
#   ]
#   引数: [ handle: begin_run の結果, emit: 進捗の受け口 ]
#   戻り値: [ code: 0=完了、1=1枚も保存できず失敗のみ・ロックを外せなかった、3=利用者が停止、75=共通キューの協調中断 ]
#   副作用: [ 保存先の state.json・failed.jsonl を書く。running を残さない ]
#   エラー: [ 描画・failed.jsonl の書込み・開始イベントの出力の失敗は、状態を error にして呼出元へ伝える ]
# }
def finish_run(handle: RunHandle, emit: Callable[[dict], None]) -> int:
    try:
        code = _run_and_record(handle, emit)
    except BaseException as exc:
        abort_run(handle, exc)  # error を残して（既に error でも上書きは同じ内容）ロックを外す
        raise
    try:
        released = _release_lock(handle.lock, handle.token)
    except Exception:
        released = False
    if not released and code == EXIT_COMPLETED:
        return EXIT_FAILED  # ロックが残った実行を成功として返さない
    return code


# {
#   責務: [ _run_and_record: 描画して、失敗一覧・最終状態・要約を書く（ロックは触らない） ]
#   引数: [ handle: begin_run の結果, emit: 進捗の受け口 ]
#   戻り値: [ code: 終了コード ]
#   エラー: [ 描画・開始イベント・failed.jsonl の書込みの失敗は、state を error にしてから伝える ]
# }
def _run_and_record(handle: RunHandle, emit: Callable[[dict], None]) -> int:
    out, run_id = handle.out, handle.run_id
    emit({"event": "start", "images": len(handle.jobs), "version": handle.version})
    start = time.perf_counter()
    outcome = run_batch(handle.jobs, handle.workers, out, emit, run_id)
    wall = time.perf_counter() - start
    summary = build_summary(outcome, handle.side, handle.version, handle.workers, wall)
    code = _exit_code(outcome)
    state = {EXIT_COMPLETED: "completed", EXIT_FAILED: "failed"}.get(code, "stopped")
    # 失敗一覧を保存できなかった実行は完了と記録しない（例外は finish_run が error にして伝える）
    with (out / FAILED_FILE).open("w", encoding="utf-8") as fh:
        for r in outcome["failed"]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    _write_json(
        out / STATE_FILE,
        {"output_kind": TEACHER_OUTPUT_KIND, "state": state, "run_id": run_id, **summary},
    )
    emit({"event": "summary", **summary})
    return code


# {
#   責務: [ _exit_code: 描画の結果から終了コードを決める ]
#   処理: [ 1: 共通キューの中断なら 75 2: 利用者の停止なら 3 3: 保存0件かつ失敗ありなら 1 4: それ以外は 0 ]
#   引数: [ outcome: run_batch の戻り値 ]
#   戻り値: [ code: 終了コード ]
# }
def _exit_code(outcome: dict) -> int:
    if outcome["stopped"] == "queue":
        return EXIT_PREEMPTED
    if outcome["stopped"] == "user":
        return EXIT_STOPPED
    if outcome["failed"] and not outcome["results"]:
        return EXIT_FAILED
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
#   責務: [ status: 保存先の状態（件数・停止要求・実行の状態）を返す。描画はしない。停止要求は今の（直近の）実行向けのものだけ数える ]
#   引数: [ out: 保存先 ]
#   戻り値: [ status: state・made・failed・stop_requested の辞書 ]
# }
def status(out: Path) -> dict:
    made = sum(1 for p in out.glob("*.json") if _is_cache_name(p.stem)) if out.exists() else 0
    failed_file = out / FAILED_FILE
    try:
        with failed_file.open(encoding="utf-8") as fh:
            failed = sum(1 for _ in fh)
    except OSError:  # 無い・開けない失敗一覧は0件として扱う
        failed = 0
    state = _read_json(out / STATE_FILE) or {}
    return {
        "state": state.get("state", "none") if isinstance(state.get("state"), str) else "none",
        "made": made,
        "failed": failed,
        "stop_requested": _control_targets(out, _state_run_id(state)),
    }


# {
#   責務: [ serve_api: 標準入力の1行1命令のJSONを処理し、結果をJSON行で標準出力へ返す ]
#   処理: [
#     1: 命令の読取は常にこのスレッドで行い、run は受理（ロックと実行IDの確定）だけを同期で行って別スレッドで描画する（実行中も status・stop を受け付ける）
#     2: run の結果は、その run の応答として実行の終了時に返す（命令に id があれば応答にも付ける。拒否した run の error にも付ける）
#     3: 実行は同時に1件。実行中の2件目の run は error を返す 4: quit・入力の終端では実行中の run の終了を待つ
#     5: 不正なJSON（深すぎる入れ子を含む）・未知の命令・不正な数値・不正な id は error を返して続ける
#   ]
#   戻り値: [ code: 0 ]
#   副作用: [ 標準出力へJSON行を書く ]
# }
def serve_api() -> int:
    active: list[threading.Thread] = []
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
        except (ValueError, RecursionError) as exc:  # JSONDecodeError は ValueError の一種
            _emit_line({"event": "error", "message": f"invalid json: {type(exc).__name__}"})
            continue
        cmd = req.get("cmd") if isinstance(req, dict) else None
        if cmd == "quit":
            break
        try:
            _dispatch_api(cmd, req, active)
        except (KeyError, TypeError, ValueError, OverflowError, OSError, RuntimeError) as exc:
            # 1件の命令の失敗で API 全体を落とさず、理由を error として返して続ける
            extra = _safe_request_id(req) if cmd == "run" else {}
            _emit_line(
                {"event": "error", "cmd": cmd, "message": f"{type(exc).__name__}: {exc}", **extra}
            )
    for thread in active:
        thread.join()
    return 0


# {
#   責務: [ _dispatch_api: 命令1件を処理し、結果をJSON行で出す。run は受理を同期で行い、描画は別スレッドへ渡して直ちに戻る ]
#   処理: [
#     1: run は id・引数を検証し、ロックと実行IDを確定してからスレッドで描画する（直後の stop がその実行に届く）
#     2: status は件数を返す 3: stop は停止を書く 4: 未知の命令は error を返す
#   ]
#   引数: [ cmd: 命令名, req: 命令の辞書, active: 実行中の run のスレッド（1件まで）を入れるリスト ]
#   戻り値: [ なし ]
#   エラー: [ KeyError・TypeError・ValueError・OverflowError・OSError・RuntimeError: 必須の値が無い、型・値が不正、実行できない、別の run が実行中 ]
# }
def _dispatch_api(cmd: object, req: dict, active: list[threading.Thread]) -> None:
    if cmd == "run":
        extra = _request_id(req)
        active[:] = [t for t in active if t.is_alive()]
        if active:
            raise RuntimeError("別の run が実行中です")
        paths, side, out, workers, limit = _api_run_args(req)
        handle = begin_run(paths, side, out, workers, limit)  # 受理: ロックと実行IDをここで確定する
        thread = threading.Thread(
            target=_api_run_thread, args=(handle, extra), name="teacher-api-run"
        )
        try:
            thread.start()
        except BaseException as exc:
            abort_run(handle, exc)  # 未起動のスレッドを active に残さず、状態とロックを片付ける
            raise
        active.append(thread)
    elif cmd == "status":
        _emit_line({"event": "status", **status(Path(req["out"]))})
    elif cmd == "stop":
        request_stop(Path(req["out"]))
        _emit_line({"event": "stop_requested"})
    else:
        _emit_line({"event": "error", "message": f"unknown cmd: {cmd}"})


# {
#   責務: [ _request_id: 命令の id を検証して応答へ引き写す辞書にする。id は有限の整数だけ受け付ける ]
#   引数: [ req: 命令の辞書 ]
#   戻り値: [ extra: id があれば {"id": 値}、無ければ空の辞書 ]
#   エラー: [ ValueError: id が整数でない（真偽値・小数・文字列・1e999 のような非有限の値を含む） ]
# }
def _request_id(req: dict) -> dict:
    if "id" not in req:
        return {}
    raw = req["id"]
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"id は整数で指定してください: {raw!r}")
    return {"id": raw}


# {
#   責務: [ _safe_request_id: エラー応答へ付ける id を返す。不正な id は付けない（Infinity などを応答へ出さないため） ]
#   引数: [ req: 命令の辞書 ]
#   戻り値: [ extra: 有効な id があれば {"id": 値}、それ以外は空の辞書 ]
# }
def _safe_request_id(req: dict) -> dict:
    try:
        return _request_id(req)
    except ValueError:
        return {}


# {
#   責務: [ _api_int: JSON命令の数値を整数にする。無限大・NaN・変換不能な値は ValueError にする ]
#   引数: [ req: 命令の辞書, key: 項目名, default: 省略時の値, minimum: 許す最小値 ]
#   戻り値: [ value: 整数 ]
#   エラー: [ ValueError: 有限の整数にできない、または minimum 未満 ]
# }
def _api_int(req: dict, key: str, default: int, minimum: int) -> int:
    raw = req.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise ValueError(f"{key} は数値で指定してください: {raw!r}")
    try:
        if isinstance(raw, float) and not math.isfinite(raw):
            raise ValueError("有限ではありません")
        value = int(raw)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{key} を整数にできません: {raw!r} ({exc})") from None
    if value < minimum:
        raise ValueError(f"{key} は {minimum} 以上にしてください: {value}")
    return value


# {
#   責務: [ _api_run_args: run 命令の引数を検証して取り出す ]
#   引数: [ req: {"list","out","side","workers","limit"} を持つ辞書 ]
#   戻り値: [ job: (画像パス, 解像度, 保存先, 同時実行数, 件数上限) ]
#   エラー: [ KeyError・OSError・ValueError: 必須の値が無い、一覧を読めない、数値が不正 ]
# }
def _api_run_args(req: dict) -> tuple[list[str], int, Path, int, int]:
    side = _api_int(req, "side", 128, 1)
    workers = _api_int(req, "workers", 1, 1)
    limit = _api_int(req, "limit", 0, 0)
    out = Path(req["out"])
    return _read_list(Path(req["list"])), side, out, workers, limit


# {
#   責務: [ _api_run_thread: 受理済みの run を実行し、その run の応答（または error）を返す ]
#   処理: [ 1: finish_run で描画する（ロックは finish_run が外す） 2: 終了コードと要約を応答にする 3: 例外は error 応答にする ]
#   引数: [ handle: begin_run の結果, extra: 応答へ付ける id の辞書 ]
#   戻り値: [ なし ]
#   副作用: [ 標準出力へ応答を1行書く ]
# }
def _api_run_thread(handle: RunHandle, extra: dict) -> None:
    try:
        events: list[dict] = []
        code = finish_run(handle, events.append)
        summary = next((e for e in reversed(events) if e.get("event") == "summary"), {})
        _emit_line({"event": "run", "code": code, "summary": summary, **extra})
    except Exception as exc:  # 実行の失敗でも API を落とさず、この run の応答として返す
        _emit_line(
            {"event": "error", "cmd": "run", "message": f"{type(exc).__name__}: {exc}", **extra}
        )


# {
#   責務: [ main: 描画の実行・停止・状態確認を行う。--api のときは標準入出力のJSON APIとして動く ]
#   処理: [ 1: 引数を読む 2: build/stop/status/api のどれかへ振り分ける ]
#   引数: [ argv: 引数（省略時は実行の引数）]
#   戻り値: [ code: 終了コード（0=完了、1=1枚も保存できず失敗のみ、3=利用者が停止、75=キューの協調中断）]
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
    with _EMIT_LOCK:  # run のスレッドと命令の読取のスレッドが同じ行へ混ざらないようにする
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
#   責務: [ _read_json: JSONファイルを読む。無い・壊れている・オブジェクトでない場合は None を返す ]
#   引数: [ path: 対象のファイル ]
#   戻り値: [ data: 読めた辞書、またはNone（配列・数値などは扱わない） ]
# }
def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


# {
#   責務: [ _state_run_id: 状態の辞書から実行IDを取り出す。文字列でなければ不明（None）にする ]
#   引数: [ state: state.json の内容（読めなければNone） ]
#   戻り値: [ run_id: 文字列の実行ID、またはNone ]
# }
def _state_run_id(state: dict | None) -> str | None:
    run_id = (state or {}).get("run_id")
    return run_id if isinstance(run_id, str) and run_id else None


# {
#   責務: [ _write_json: JSONを一意な一時ファイル経由で原子的に書く（読み手が途中の内容を見ず、並行の書き手が衝突しないように） ]
#   処理: [ 1: 同じフォルダに 実行ごと・呼出しごとに一意な一時ファイルを作る 2: 書いて os.replace で置換 3: 失敗したら自分の一時ファイルだけ消す ]
#   引数: [ path: 書く先, data: 書く辞書 ]
#   戻り値: [ なし ]
# }
def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        # Windowsは同じ宛先への同時の置換で一時的に PermissionError になるため、短く再試行する
        for attempt in range(50):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(0.01)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
