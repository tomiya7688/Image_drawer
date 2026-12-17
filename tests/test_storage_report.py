"""容量確認（storage report）の読み取り専用テスト。

一時フォルダにファイルを作り、容量・件数・片付け候補の有無を確かめる。PIDの生死は注入する。
"""

import os
from pathlib import Path

import pytest

from image_drawer.storage import main, scan_storage
from image_drawer.storage.cli import NOT_DELETED_NOTICE
from image_drawer.storage.report import find_candidates, folder_usage

# 停止したままのロックに書くテスト用のPID（実在を仮定しない）
DEAD_PID = 44012


# {
#   責務: [ _write: テスト用のファイルを親フォルダごと作る ]
#   処理: [ 1: 親フォルダを作る 2: バイト列を書く ]
#   引数: [ path: 作るファイル, data: 書くバイト列 ]
#   戻り値: [ なし ]
#   副作用: [ ファイルを作る ]
# }
def _write(path: Path, data: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


# {
#   責務: [ _kinds_by_name: 候補を「ファイル名→種類」の辞書にする ]
#   引数: [ candidates: find_candidates の戻り値 ]
#   戻り値: [ kinds: ファイル名をキー、種類を値とする辞書 ]
# }
def _kinds_by_name(candidates: list[dict]) -> dict[str, str]:
    return {Path(c["path"]).name: c["kind"] for c in candidates}


# {
#   責務: [ test_folder_usage_totals_bytes_and_files: 容量と件数が実際のファイルと一致することを確かめる ]
#   処理: [ 1: 3ファイルを作る 2: folder_usage の合計を比べる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_folder_usage_totals_bytes_and_files(tmp_path: Path) -> None:
    _write(tmp_path / "teacher-cache" / "a.bin", b"a" * 10)
    _write(tmp_path / "outputs" / "b.png", b"b" * 5)
    _write(tmp_path / "c.txt", b"c" * 3)

    usage = folder_usage(tmp_path)

    assert usage == {"bytes": 18, "files": 3}


# {
#   責務: [ test_each_candidate_kind_is_listed_with_reason: 3種類の候補が理由つきで列挙されることを確かめる ]
#   処理: [ 1: 失敗の記録・停止したロック・途中のファイルを作る 2: PIDは死んでいると注入する 3: 種類と理由を比べる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_each_candidate_kind_is_listed_with_reason(tmp_path: Path) -> None:
    cache = tmp_path / "teacher-cache"
    _write(cache / "failed.jsonl", b'{"error": "x"}\n')
    _write(cache / "run.lock", f"{DEAD_PID}:tok".encode("ascii"))
    _write(cache / "image.png.tmp", b"partial")

    candidates = find_candidates(tmp_path, pid_alive=lambda pid: False)
    by_name = {Path(c["path"]).name: c for c in candidates}

    assert by_name["failed.jsonl"]["kind"] == "failed_record"
    assert by_name["failed.jsonl"]["reason"] == "失敗の記録（再実行で作り直せる）"
    assert by_name["run.lock"]["kind"] == "stale_lock"
    assert f"PID {DEAD_PID} は動いていません" in by_name["run.lock"]["reason"]
    assert by_name["image.png.tmp"]["kind"] == "temp_file"
    assert by_name["image.png.tmp"]["reason"] == "途中で止まった書き込みの残り"
    assert by_name["image.png.tmp"]["bytes"] == len(b"partial")


# {
#   責務: [ test_live_pid_lock_is_not_listed: 生きているPIDのロックは候補にしないことを確かめる ]
#   処理: [ 1: run.lock を作る 2: PIDは生きていると注入する 3: 候補が空であることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_live_pid_lock_is_not_listed(tmp_path: Path) -> None:
    _write(tmp_path / "run.lock", f"{os.getpid()}:tok".encode("ascii"))

    assert find_candidates(tmp_path, pid_alive=lambda pid: True) == []


# {
#   責務: [ test_unreadable_lock_is_not_listed: PIDが読めないロックは生死不明として候補にしないことを確かめる ]
#   処理: [ 1: 中身の壊れた run.lock を作る 2: 候補が空であることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_unreadable_lock_is_not_listed(tmp_path: Path) -> None:
    _write(tmp_path / "run.lock", b"not-a-pid")

    assert find_candidates(tmp_path, pid_alive=lambda pid: False) == []


# {
#   責務: [ test_images_models_and_cache_results_are_not_listed: 画像・モデル・完成した結果が候補に入らないことを確かめる ]
#   処理: [ 1: 画像・モデル・完成キャッシュ(.json)を作る 2: 候補が空であることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_images_models_and_cache_results_are_not_listed(tmp_path: Path) -> None:
    _write(tmp_path / "outputs" / "a.png", b"img")
    _write(tmp_path / "models" / "m.safetensors", b"model")
    _write(tmp_path / "teacher-cache" / "0123abcd.json", b"{}")

    assert find_candidates(tmp_path, pid_alive=lambda pid: False) == []


# {
#   責務: [ test_symlinks_are_not_followed: リンク先の容量を数えず、候補にもしないことを確かめる ]
#   処理: [ 1: 外側に大きなファイルを作る 2: 内側からそこへのリンクを張る（不可なら skip） 3: 容量と候補を確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_symlinks_are_not_followed(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    _write(outside / "big.bin", b"z" * 1000)
    root = tmp_path / "root"
    root.mkdir()
    _write(root / "own.bin", b"o" * 4)
    try:
        os.symlink(outside, root / "linked-dir", target_is_directory=True)
        os.symlink(outside / "big.bin", root / "linked.bin")
    except OSError:
        pytest.skip("シンボリックリンクを作れない環境です")

    assert folder_usage(root) == {"bytes": 4, "files": 1}
    assert find_candidates(root, pid_alive=lambda pid: False) == []


# {
#   責務: [ test_scan_storage_reports_folders_and_totals: 直下フォルダ別の内訳と合計を確かめる ]
#   処理: [ 1: 2フォルダを作る 2: scan_storage の内訳と合計を比べる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_scan_storage_reports_folders_and_totals(tmp_path: Path) -> None:
    _write(tmp_path / "outputs" / "a.png", b"a" * 7)
    _write(tmp_path / "teacher-cache" / "b.json", b"b" * 2)

    report = scan_storage(tmp_path, pid_alive=lambda pid: False)

    folders = {f["name"]: (f["bytes"], f["files"]) for f in report["folders"]}
    assert folders == {"outputs": (7, 1), "teacher-cache": (2, 1)}
    assert report["totals"] == {"bytes": 9, "files": 2}
    assert report["candidates"] == []


# {
#   責務: [ test_cli_exits_1_when_root_is_missing: 存在しないフォルダで終了コード1と標準エラーを確かめる ]
#   処理: [ 1: 無いパスで main を呼ぶ 2: 終了コードと標準エラーを確かめる ]
#   引数: [ tmp_path: 一時フォルダ, capsys: 標準出力・標準エラーの取得 ]
#   戻り値: [ なし ]
# }
def test_cli_exits_1_when_root_is_missing(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    code = main(["--root", str(tmp_path / "missing")])

    assert code == 1
    assert "見つかりません" in capsys.readouterr().err


# {
#   責務: [ test_cli_exits_0_and_states_nothing_deleted: 正常終了と「削除していない」の表示を確かめる ]
#   処理: [ 1: 候補を1つ作る 2: main を呼ぶ 3: 終了コード・表示・ファイルが残っていることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ, capsys: 標準出力の取得 ]
#   戻り値: [ なし ]
# }
def test_cli_exits_0_and_states_nothing_deleted(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    _write(tmp_path / "failed.jsonl", b"{}\n")

    code = main(["--root", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "削除はしていません" in out
    assert NOT_DELETED_NOTICE in out
    assert (tmp_path / "failed.jsonl").exists()
