"""ディスク使用量と片付け候補を調べる関数群。

調べる関数（folder_usage・find_candidates・scan_storage）は読み取り専用。
自動の片付け（auto_cleanup）は、危険のないゴミ（途中の .tmp・停止したロック）だけを消し、記録を残す。
ファイルの中身は読まず、名前・サイズ・更新時刻・PIDだけを使う。
"""

import datetime
import os
import stat
import time
from pathlib import Path
from collections.abc import Callable

# 教師描画の失敗記録ファイル名（build.py の FAILED_FILE と同じ値）
FAILED_FILE = "failed.jsonl"
# 実行中の所有者を書く排他ロックのファイル名（build.py の LOCK_FILE と同じ値）
LOCK_FILE = "run.lock"
# 途中で止まった書き込みの残りとみなす拡張子
TEMP_SUFFIX = ".tmp"
# 数値の文字列が PID として読めることを示すための区切り（ロックの内容は "<pid>:<token>"）
LOCK_SEPARATOR = ":"
# 自動で消してよい途中ファイルの条件: 更新から この秒数（60分）以上経っていること
AUTO_TEMP_AGE_SECONDS = 60 * 60
# 自動で消してよい候補の種類。これ以外（失敗の記録・完成した結果・画像・モデル等）は自動では消さない
AUTO_KINDS = frozenset({"temp_file", "stale_lock"})
# 自動片付けの記録ファイル名（ルート直下に追記する。1行1件）
CLEANUP_LOG = "storage_cleanup.log"
# Windows のリパースポイント（シンボリックリンク・ジャンクション）を示すファイル属性
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400


# {
#   責務: [ folder_usage: フォルダ配下の通常ファイルの合計サイズと件数を数える ]
#   処理: [ 1: os.walk を followlinks=False で回す 2: シンボリックリンクのファイルを除外する 3: 残りのサイズと件数を足す ]
#   引数: [ root: 数えるフォルダ ]
#   戻り値: [ usage: bytes（合計バイト）と files（件数）を持つ辞書 ]
#   エラー: [ 読めないファイルは数えずに飛ばす ]
# }
def folder_usage(root: Path) -> dict:
    total_bytes = 0
    file_count = 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for name in filenames:
            path = os.path.join(dirpath, name)
            # リンク先の容量を数えると別の場所を読んでしまうため、リンクは無視する
            if os.path.islink(path):
                continue
            try:
                total_bytes += os.path.getsize(path)
            except OSError:
                # 読めない・消えたファイルは数えない
                continue
            file_count += 1
    return {"bytes": total_bytes, "files": file_count}


# {
#   責務: [ _default_pid_alive: 指定のPIDのプロセスが今も動いているかを返す ]
#   処理: [ 1: Windowsは OpenProcess と終了コードで確かめる（開けない理由が存在しないPIDの場合だけ死んでいると扱う） 2: それ以外は signal 0 で確かめる ]
#   引数: [ pid: 確かめるPID ]
#   戻り値: [ alive: 動いていればTrue。確かめられない場合もTrue ]
#   補足: [ 標準ライブラリだけで判定する。Windowsの os.kill(pid, 0) は Ctrl+C を送るため使わない。不明は生きていると扱い、誤って候補にしない ]
# }
def _default_pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            # ERROR_INVALID_PARAMETER(87) は存在しないPID。権限不足などそれ以外は不明なので生きていると扱う
            return kernel32.GetLastError() != 87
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
#   責務: [ _read_lock_pid: ロックファイルに書かれたPIDを読む ]
#   処理: [ 1: ファイルを読む 2: 区切り文字より前を整数にする 3: 失敗したらNoneを返す ]
#   引数: [ lock: ロックファイルのパス ]
#   戻り値: [ pid: 読めればPID、読めなければNone ]
# }
def _read_lock_pid(lock: Path) -> int | None:
    try:
        text = lock.read_text(encoding="ascii")
        return int(text.split(LOCK_SEPARATOR, 1)[0].strip())
    except (OSError, ValueError):
        return None


# {
#   責務: [ find_candidates: 片付けてよい候補（失敗の記録・止まったロック・途中のファイル）を列挙する ]
#   処理: [ 1: os.walk で通常ファイルを順に見る 2: 名前が failed.jsonl なら失敗の記録 3: run.lock で所有PIDが生きていなければ止まったロック 4: 拡張子が .tmp なら途中のファイル ]
#   引数: [ root: 調べるフォルダ, pid_alive: PIDの生死を返す関数（テストでは注入する） ]
#   戻り値: [ candidates: path・kind・bytes・reason を持つ辞書の一覧 ]
#   副作用: [ なし（読み取りのみ） ]
#   補足: [ PIDが読めないロックは生死不明として候補にしない。画像・モデル・完成したキャッシュは判定対象にしない ]
# }
def find_candidates(root: Path, pid_alive: Callable[[int], bool]) -> list[dict]:
    candidates: list[dict] = []
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for name in filenames:
            path = Path(dirpath) / name
            if os.path.islink(path):
                continue
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            if name == FAILED_FILE:
                candidates.append(
                    {
                        "path": str(path),
                        "kind": "failed_record",
                        "bytes": size,
                        "reason": "失敗の記録（再実行で作り直せる）",
                    }
                )
            elif name == LOCK_FILE:
                pid = _read_lock_pid(path)
                # PIDが読めない、または生きているロックは候補にしない
                if pid is not None and not pid_alive(pid):
                    candidates.append(
                        {
                            "path": str(path),
                            "kind": "stale_lock",
                            "bytes": size,
                            "reason": f"停止したままのロック（PID {pid} は動いていません）",
                        }
                    )
            elif name.lower().endswith(TEMP_SUFFIX):
                candidates.append(
                    {
                        "path": str(path),
                        "kind": "temp_file",
                        "bytes": size,
                        "reason": "途中で止まった書き込みの残り",
                    }
                )
    return candidates


# {
#   責務: [ scan_storage: フォルダごとの容量と片付け候補をまとめて返す ]
#   処理: [ 1: 直下のフォルダごとに容量を数える 2: 候補を列挙する 3: 根のフォルダ全体の合計を付けて返す ]
#   引数: [ root: 調べるフォルダ, pid_alive: PIDの生死を返す関数（省略時は標準ライブラリで判定） ]
#   戻り値: [ report: root・folders・candidates・totals を持つ辞書 ]
#   副作用: [ なし（読み取りのみ） ]
# }
def scan_storage(root: Path, pid_alive: Callable[[int], bool] | None = None) -> dict:
    alive = pid_alive if pid_alive is not None else _default_pid_alive
    root = Path(root)
    folders = []
    try:
        children = sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink())
    except OSError:
        children = []
    for child in children:
        usage = folder_usage(child)
        folders.append({"name": child.name, "path": str(child), **usage})
    return {
        "root": str(root),
        "folders": folders,
        "candidates": find_candidates(root, alive),
        "totals": folder_usage(root),
    }


# {
#   責務: [ _is_link_like: パスがシンボリックリンク・ジャンクション・通常でないファイルなら真を返す ]
#   処理: [ 1: lstat で種類を見る 2: リンクまたは通常ファイル以外なら真 3: Windowsのリパースポイント属性があれば真 ]
#   引数: [ path: 確かめるパス ]
#   戻り値: [ link_like: 消してはいけない形ならTrue。読めない場合もTrue ]
#   補足: [ リンク先を辿らないため、リンク・ジャンクションは片付けの対象から外す ]
# }
def _is_link_like(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return True
    return bool(getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT)


# {
#   責務: [ _is_under_root: 実体のパスがルートの配下にあるかを確かめる ]
#   処理: [ 1: パスを実体に解決する（途中のジャンクションも展開される） 2: 解決後がルートの配下か見る 3: ルート自身は除外する ]
#   引数: [ path: 確かめるパス, root: 解決済みのルートパス ]
#   戻り値: [ inside: ルート配下の別のパスならTrue ]
# }
def _is_under_root(path: Path, root: Path) -> bool:
    try:
        resolved = path.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError):
        return False
    return resolved != root


# {
#   責務: [ _still_eligible: 候補が今も自動片付けの条件を満たすかを、消す直前に確かめる ]
#   処理: [ 1: 種類が自動対象か見る 2: 途中ファイルなら .tmp かつ更新から60分以上か確かめる 3: ロックなら中のPIDが読めて動いていないか確かめる ]
#   引数: [ path: 候補のパス, kind: 候補の種類, pid_alive: PIDの生死を返す関数, now: 現在時刻（UNIX秒）]
#   戻り値: [ eligible: 条件を満たすならTrue ]
#   補足: [ 読めない・消えた場合はFalse（消さない） ]
# }
def _still_eligible(path: Path, kind: str, pid_alive: Callable[[int], bool], now: float) -> bool:
    if kind not in AUTO_KINDS:
        return False
    try:
        if kind == "temp_file":
            if not path.name.lower().endswith(TEMP_SUFFIX):
                return False
            return now - os.lstat(path).st_mtime >= AUTO_TEMP_AGE_SECONDS
        if path.name != LOCK_FILE:
            return False
        pid = _read_lock_pid(path)
        return pid is not None and not pid_alive(pid)
    except OSError:
        return False


# {
#   責務: [ collect_auto_targets: 自動で消してよい候補（途中の.tmpと停止したロック）だけを集める ]
#   処理: [ 1: find_candidates で候補を列挙する 2: 自動対象の種類に絞る 3: 消す直前と同じ条件（60分・PIDの生死）で確かめる ]
#   引数: [ root: 調べるフォルダ, pid_alive: PIDの生死を返す関数（省略時は標準ライブラリ）, now: 現在時刻（UNIX秒、省略時は今）]
#   戻り値: [ targets: path・kind・bytes・reason を持つ辞書の一覧 ]
#   副作用: [ なし（読み取りのみ） ]
# }
def collect_auto_targets(
    root: Path,
    pid_alive: Callable[[int], bool] | None = None,
    now: float | None = None,
) -> list[dict]:
    alive = pid_alive if pid_alive is not None else _default_pid_alive
    current = time.time() if now is None else now
    return [
        c
        for c in find_candidates(root, alive)
        if _still_eligible(Path(c["path"]), c["kind"], alive, current)
    ]


# {
#   責務: [ _append_log: 片付けの記録を1行追記する ]
#   処理: [ 1: ルート直下の記録ファイルを追記で開く 2: 時刻・操作・ルートからの相対パス・サイズ・理由を1行で書く ]
#   引数: [ root: ルート, now: 時刻（UNIX秒）, action: 操作名（deleted・skipped・error）, rel: ルートからの相対パス, size: バイト数, reason: 理由 ]
#   戻り値: [ なし ]
#   副作用: [ 記録ファイルに1行追記する。書けなくても例外は外へ出さない ]
#   補足: [ 絶対パス・ユーザー名・例外のメッセージは書かない（個人情報を残さないため） ]
# }
def _append_log(root: Path, now: float, action: str, rel: str, size: int, reason: str) -> None:
    stamp = datetime.datetime.fromtimestamp(now).isoformat(timespec="seconds")
    line = f"{stamp}\t{action}\t{rel}\t{size}\t{reason}\n"
    try:
        with open(root / CLEANUP_LOG, "a", encoding="utf-8") as handle:
            handle.write(line)
    except OSError:
        pass


# {
#   責務: [ delete_auto_targets: 候補のうち条件を満たす自動対象だけを消し、記録する ]
#   処理: [ 1: 種類・ルート配下・リンクでないことを消す直前に確かめる 2: 条件を再確認してから削除する 3: 成功・スキップ・失敗を記録に1行ずつ残す ]
#   引数: [ root: ルート, targets: collect_auto_targets の戻り値, pid_alive: PIDの生死を返す関数, now: 現在時刻（UNIX秒）]
#   戻り値: [ result: deleted（消した件の一覧）・skipped（件数）・errors（失敗の件数）を持つ辞書 ]
#   副作用: [ 対象ファイルを削除し、CLEANUP_LOG に追記する ]
#   エラー: [ 1件の削除に失敗しても他の候補は続ける。失敗は記録し件数に入れる ]
# }
def delete_auto_targets(
    root: Path,
    targets: list[dict],
    pid_alive: Callable[[int], bool] | None = None,
    now: float | None = None,
) -> dict:
    root_path = Path(root)
    alive = pid_alive if pid_alive is not None else _default_pid_alive
    current = time.time() if now is None else now
    root_resolved = root_path.resolve()
    deleted: list[dict] = []
    skipped = 0
    errors = 0
    for target in targets:
        path = Path(target.get("path", ""))
        kind = target.get("kind", "")
        reason = target.get("reason", "")
        try:
            rel = path.relative_to(root_path).as_posix()
        except ValueError:
            rel = path.name
        if kind not in AUTO_KINDS or _is_link_like(path) or not _is_under_root(path, root_resolved):
            skipped += 1
            _append_log(
                root_path, current, "skipped", rel, 0, "対象外（種類・配置・リンクの確認で除外）"
            )
            continue
        if not _still_eligible(path, kind, alive, current):
            skipped += 1
            _append_log(root_path, current, "skipped", rel, 0, "消す直前の確認で条件外")
            continue
        size = 0
        try:
            size = os.lstat(path).st_size
            os.remove(path)
        except OSError as exc:
            errors += 1
            _append_log(
                root_path, current, "error", rel, size, f"削除できません（{type(exc).__name__}）"
            )
            continue
        deleted.append({"path": str(path), "kind": kind, "bytes": size, "reason": reason})
        _append_log(root_path, current, "deleted", rel, size, reason)
    return {"deleted": deleted, "skipped": skipped, "errors": errors}


# {
#   責務: [ auto_cleanup: 起動時に、危険のない途中ファイルと停止したロックを自動で片付ける ]
#   処理: [ 1: 自動対象を集める 2: 条件を確かめて消し、記録する 3: 例外は捕まえて記録し、呼び出し元を止めない ]
#   引数: [ root: 片付けるフォルダ, pid_alive: PIDの生死を返す関数（テストで注入、省略時は標準ライブラリ）, now: 現在時刻（UNIX秒、省略時は今） ]
#   戻り値: [ result: deleted・skipped・errors を持つ辞書（失敗時は errors が1）]
#   副作用: [ 自動対象のファイルを削除し、ルート直下の storage_cleanup.log に追記する ]
#   エラー: [ 想定外の例外は握りつぶさず記録に残し、errors=1 で返す。起動は止めない ]
#   補足: [ 画像・モデル・学習データ・完成したキャッシュ・failed.jsonl・state.json・run.lock.guard は対象外 ]
# }
def auto_cleanup(
    root: Path,
    pid_alive: Callable[[int], bool] | None = None,
    now: float | None = None,
) -> dict:
    current = time.time() if now is None else now
    try:
        root_path = Path(root)
        if not root_path.is_dir():
            return {"deleted": [], "skipped": 0, "errors": 0}
        targets = collect_auto_targets(root_path, pid_alive, current)
        return delete_auto_targets(root_path, targets, pid_alive, current)
    except Exception as exc:  # 起動を止めない。例外の種類だけを記録する
        _append_log(
            Path(root), current, "error", "-", 0, f"自動の片付けに失敗（{type(exc).__name__}）"
        )
        return {"deleted": [], "skipped": 0, "errors": 1}
