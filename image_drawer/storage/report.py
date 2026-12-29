"""ディスク使用量と片付け候補を調べる関数群。

調べる関数（folder_usage・find_candidates・scan_storage）は読み取り専用。
自動の片付け（auto_cleanup）は、危険のないゴミ（途中の .tmp・停止したロック）だけを消し、記録を残す。
ファイルの中身は読まず、名前・サイズ・更新時刻・PIDだけを使う。
"""

import datetime
import json
import logging
import os
import stat
import threading
import time
from pathlib import Path
from collections.abc import Callable, Collection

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
# 教師描画の保存先が作ったことを示す目印のファイル名（build.py の STATE_FILE と同じ値）
TEACHER_STATE_FILE = "state.json"
# 目印として認める教師描画の識別子（build.py が state.json に書く output_kind と同じ値）
TEACHER_OUTPUT_KIND = "teacher_build"
# 目印を読む上限のバイト数（これより大きいファイルは目印として読まない）
MARKER_MAX_BYTES = 64 * 1024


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
#   責務: [ _lstat_identity: リンクでない通常ファイルの識別子（デバイス・inode・サイズ・更新時刻）を返す ]
#   処理: [ 1: lstat で種類を見る（リンク・通常でないもの・リパースポイントは対象外） 2: 通常ファイルなら (st_dev, st_ino, st_size, st_mtime) を返す ]
#   引数: [ path: 識別子を取るパス ]
#   戻り値: [ identity: 通常ファイルなら4要素のタプル、対象外・読めない・消えた場合は None ]
#   補足: [ 候補の収集時と削除直前の両方で使い、同じ実体かを比べる。リンクへの差し替えは通常ファイルでないため None になる ]
# }
def _lstat_identity(path: Path) -> tuple | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None
    if getattr(st, "st_file_attributes", 0) & _FILE_ATTRIBUTE_REPARSE_POINT:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime)


# {
#   責務: [ collect_auto_targets: 自動で消してよい候補（途中の.tmpと停止したロック）だけを集め、確認時点の識別子を付ける ]
#   処理: [ 1: find_candidates で候補を列挙する 2: exclude と実体が同じ候補を外す 3: 消す直前と同じ条件（60分・PIDの生死）で確かめる 4: 条件を満たした候補に _lstat_identity の識別子を identity として付ける ]
#   引数: [ root: 調べるフォルダ, pid_alive: PIDの生死を返す関数（省略時は標準ライブラリ）, now: 現在時刻（UNIX秒、省略時は今）, exclude: 片付けないファイルのパスの集合（省略時は空） ]
#   戻り値: [ targets: path・kind・bytes・reason・identity を持つ辞書の一覧 ]
#   副作用: [ なし（読み取りのみ） ]
#   補足: [ 識別子が取れない候補（リンク・読めないもの）は含めない。exclude との比較は realpath と normcase を通した値で行う ]
# }
def collect_auto_targets(
    root: Path,
    pid_alive: Callable[[int], bool] | None = None,
    now: float | None = None,
    exclude: Collection[Path] = (),
) -> list[dict]:
    alive = pid_alive if pid_alive is not None else _default_pid_alive
    current = time.time() if now is None else now
    targets: list[dict] = []
    # 表記の違い（大文字小文字・区切り文字・相対指定）に左右されないよう、実体のパスで比べる
    excluded = {os.path.normcase(os.path.realpath(item)) for item in exclude}
    for candidate in find_candidates(root, alive):
        path = Path(candidate["path"])
        if os.path.normcase(os.path.realpath(path)) in excluded:
            continue
        if not _still_eligible(path, candidate["kind"], alive, current):
            continue
        identity = _lstat_identity(path)
        if identity is None:
            continue
        targets.append({**candidate, "identity": identity})
    return targets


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
#   処理: [ 1: 種類・ルート配下・リンクでないことを確かめる 2: 条件を再確認する 3: 削除の直前に _lstat_identity で識別子を取り直し、収集時の identity と一致した時だけ削除する 4: 一致しなければ消さず「差し替えを検出のため見送り」と記録する 5: 成功・スキップ・失敗を記録に1行ずつ残す ]
#   引数: [ root: ルート, targets: collect_auto_targets の戻り値（identity を持つもの）, pid_alive: PIDの生死を返す関数, now: 現在時刻（UNIX秒）]
#   戻り値: [ result: deleted（消した件の一覧）・skipped（件数）・errors（失敗の件数）を持つ辞書 ]
#   副作用: [ 対象ファイルを削除し、CLEANUP_LOG に追記する ]
#   エラー: [ 1件の削除に失敗しても他の候補は続ける。失敗は記録し件数に入れる ]
#   補足: [ identity が無い候補は差し替えの確認ができないため消さない。Windowsでは再確認から os.remove までの間の差し替えを OS の制約で完全には防げない（残る隙間は小さいが0ではない）。その隙間は利用者のフォルダ内に限られ、別の場所へのリンク先は消さない ]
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
        # 収集時の実体と今の実体が同じかを確かめ、別のものへ差し替えられていれば消さない
        recorded = target.get("identity")
        if recorded is None or _lstat_identity(path) != recorded:
            skipped += 1
            _append_log(root_path, current, "skipped", rel, 0, "差し替えを検出のため見送り")
            continue
        size = recorded[2]
        try:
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
#   引数: [ root: 片付けるフォルダ, pid_alive: PIDの生死を返す関数（テストで注入、省略時は標準ライブラリ）, now: 現在時刻（UNIX秒、省略時は今）, exclude: 片付けないファイルのパスの集合（省略時は空） ]
#   戻り値: [ result: deleted・skipped・errors を持つ辞書（失敗時は errors が1）]
#   副作用: [ 自動対象のファイルを削除し、ルート直下の storage_cleanup.log に追記する ]
#   エラー: [ 想定外の例外は握りつぶさず記録に残し、errors=1 で返す。起動は止めない ]
#   補足: [ 画像・モデル・学習データ・完成したキャッシュ・failed.jsonl・state.json・run.lock.guard は対象外 ]
# }
def auto_cleanup(
    root: Path,
    pid_alive: Callable[[int], bool] | None = None,
    now: float | None = None,
    exclude: Collection[Path] = (),
) -> dict:
    current = time.time() if now is None else now
    try:
        root_path = Path(root)
        if not root_path.is_dir():
            return {"deleted": [], "skipped": 0, "errors": 0}
        targets = collect_auto_targets(root_path, pid_alive, current, exclude)
        return delete_auto_targets(root_path, targets, pid_alive, current)
    except Exception as exc:  # 起動を止めない。例外の種類だけを記録する
        _append_log(
            Path(root), current, "error", "-", 0, f"自動の片付けに失敗（{type(exc).__name__}）"
        )
        return {"deleted": [], "skipped": 0, "errors": 1}


# {
#   責務: [ has_teacher_marker: 保存先が教師描画の作ったフォルダだと確かめる目印（state.json）があるかを判定する ]
#   処理: [ 1: state.json がリンクでない通常ファイルか確かめ、上限付きで読む 2: UTF-8のJSONとして読み、辞書であることを確かめる 3: output_kind が教師描画の識別子で、run_id が空でない文字列か確かめる ]
#   引数: [ root: 片付けの候補になる保存先 ]
#   戻り値: [ marked: 目印が正しく読めた時だけTrue。無い・壊れている・別の形式・読めない時はFalse ]
#   副作用: [ なし（読み取りのみ） ]
#   エラー: [ 読めない・壊れている・入れ子が深すぎる（RecursionError を含む）場合は例外を出さずFalse を返す。理由もパスも記録しない ]
#   補足: [ 目印の中身は識別子の確認にだけ使う。ファイルの中身は他の項目を見ない。上限内でも入れ子が深いJSONは解析で止まるため、解析の例外はすべて目印なしとして扱う ]
# }
def has_teacher_marker(root: Path) -> bool:
    marker = Path(root) / TEACHER_STATE_FILE
    try:
        if _is_link_like(marker) or not marker.is_file():
            return False
    except OSError:
        return False
    try:
        # 入れ子が深いJSONはRecursionErrorになるため、解析の例外はすべて目印なしとして扱う
        with marker.open("rb") as stream:
            raw = stream.read(MARKER_MAX_BYTES + 1)
        if len(raw) > MARKER_MAX_BYTES:
            return False
        data = json.loads(raw.decode("utf-8"))
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    run_id = data.get("run_id")
    return (
        data.get("output_kind") == TEACHER_OUTPUT_KIND and isinstance(run_id, str) and run_id != ""
    )


# {
#   責務: [ is_too_broad_root: 自動で片付けるには広すぎる保存先かを判定する ]
#   処理: [ 1: 両方を実体のパスに解決する 2: ファイルシステムのルートなら真 3: プロジェクトのルートと同じか上位なら真 ]
#   引数: [ root: 片付け先の候補, project_root: プロジェクトのルート ]
#   戻り値: [ too_broad: 片付けてはいけないならTrue。解決できない場合もTrue ]
#   補足: [ 保存先の中身は調べない ]
# }
def is_too_broad_root(root: Path, project_root: Path) -> bool:
    try:
        resolved = Path(root).resolve()
        project = Path(project_root).resolve()
    except (OSError, RuntimeError, ValueError):
        return True
    return resolved == resolved.parent or project.is_relative_to(resolved)


# {
#   責務: [ start_cleanup_thread: 保存先のフォルダがあれば、安全規則と目印を確かめて別スレッドで1回片付ける（起動時と教師描画の開始時の共通処理） ]
#   処理: [ 1: 保存先が未指定か存在しなければ何もしない 2: 広すぎる保存先はログに1行残して何もしない 3: 目印が無ければ（marked が無い時は has_teacher_marker で1回だけ確かめて）ログに1行残して何もしない 4: 別スレッドで片付けを1回呼ぶ 5: 失敗はログに1行だけ残す ]
#   引数: [ root: 片付ける保存先（未指定はNone）, project_root: プロジェクトのルート, cleanup: 片付けの関数（省略時は呼ぶ時点の auto_cleanup）, exclude: 片付けないファイルのパスの集合（省略時は空。指定した時だけ片付けの関数へ渡す）, marked: 呼び出し元が片付けの前に確かめた目印の有無（None の時はこの関数の中で確かめる。教師描画の開始時は、開始の記録を書く前の値を渡す） ]
#   戻り値: [ thread: 開始したスレッド。何もしない時と開始できない時はNone ]
#   副作用: [ 保存先の中の途中ファイルと止まったロックを削除する ]
#   補足: [ 保存先の中をすべてたどるため呼び出し元とは別のスレッドで行う。ログにパスやPIDは出さない ]
# }
def start_cleanup_thread(
    root: Path | None,
    project_root: Path,
    cleanup: Callable[..., dict] | None = None,
    exclude: Collection[Path] = (),
    marked: bool | None = None,
) -> threading.Thread | None:
    if root is None or not os.path.isdir(root):
        return None
    logger = logging.getLogger(__name__)
    if is_too_broad_root(root, project_root):
        logger.warning("保存先の範囲が広すぎるため、自動の片付けを行いません")
        return None
    # 目印は片付けの前に1回だけ確かめる。教師描画の開始時は呼び出し元が開始の記録の前に確かめた値を使う
    is_marked = has_teacher_marker(root) if marked is None else marked
    if not is_marked:
        logger.info("教師描画の保存先の目印が無いため、自動の片付けを行いません")
        return None
    run_cleanup = auto_cleanup if cleanup is None else cleanup

    # {
    #   責務: [ work: 片付けを実行し、失敗をログに残す ]
    #   処理: [ 1: 片付けを呼ぶ 2: 失敗の件数か例外の種類を1行で書く ]
    #   引数: [ なし ]
    #   戻り値: [ なし ]
    # }
    def work() -> None:
        try:
            options = {"exclude": exclude} if exclude else {}
            errors = run_cleanup(root, **options)["errors"]
        except Exception as error:  # 片付けの失敗で呼び出し元を止めない
            logger.warning("自動の片付けに失敗しました: %s", type(error).__name__)
            return
        if errors:
            logger.warning("自動の片付けで失敗がありました: %d件", errors)

    thread = threading.Thread(target=work, name="storage-auto-cleanup", daemon=True)
    try:
        thread.start()
    except RuntimeError as error:
        logger.warning("自動の片付けを開始できません: %s", type(error).__name__)
        return None
    return thread
