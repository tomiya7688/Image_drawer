"""ディスク使用量と片付け候補を調べる読み取り専用の関数群。

削除・移動・書き換えは一切しない。ファイルの中身は読まず、名前・サイズ・PIDだけを使う。
"""

import os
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
