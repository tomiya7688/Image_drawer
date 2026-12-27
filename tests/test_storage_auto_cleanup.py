"""自動の片付け（auto_cleanup）のテスト。

消してよいのは「更新から60分以上経った .tmp」と「PIDが動いていない run.lock」だけであることを確かめる。
PIDの生死は注入し、実際のプロセスには依存しない。時刻も注入する。
"""

import json
import os
import time
from pathlib import Path

import pytest

from image_drawer.storage import report
from image_drawer.storage.report import (
    CLEANUP_LOG,
    TEACHER_OUTPUT_KIND,
    TEACHER_STATE_FILE,
    auto_cleanup,
    collect_auto_targets,
    delete_auto_targets,
    has_teacher_marker,
    start_cleanup_thread,
)

# 停止したままのロックに書くテスト用のPID（実在を仮定しない）
DEAD_PID = 44012
# 現在時刻（UNIX秒）として使う固定値
NOW = 1_800_000_000.0
# 60分より前の更新時刻（秒）
OLD = NOW - 3601
# 60分未満の更新時刻（秒）
RECENT = NOW - 600


# {
#   責務: [ _write: テスト用のファイルを親フォルダごと作り、更新時刻を指定する ]
#   処理: [ 1: 親フォルダを作る 2: バイト列を書く 3: 更新時刻を設定する ]
#   引数: [ path: 作るファイル, data: 書くバイト列, mtime: 更新時刻（UNIX秒、省略時は書いた時刻のまま） ]
#   戻り値: [ なし ]
#   副作用: [ ファイルを作る ]
# }
def _write(path: Path, data: bytes = b"x", mtime: float | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if mtime is not None:
        os.utime(path, (mtime, mtime))


# {
#   責務: [ _keep_set: 消えてはいけないファイル一式を作る ]
#   処理: [ 1: 画像・モデル・学習データ・完成キャッシュ・失敗の記録・状態・ロックの保護ファイルを作る ]
#   引数: [ root: 一時フォルダ ]
#   戻り値: [ paths: 作ったファイルの一覧 ]
#   副作用: [ ファイルを作る ]
# }
def _keep_set(root: Path) -> list[Path]:
    paths = [
        root / "outputs" / "a.png",
        root / "models" / "m.safetensors",
        root / "dataset" / "train.jsonl",
        root / "teacher-cache" / "0123abcd.json",
        root / "teacher-cache" / "failed.jsonl",
        root / "state.json",
        root / "teacher-cache" / "run.lock.guard",
    ]
    for path in paths:
        _write(path, b"keep", mtime=OLD)
    return paths


# {
#   責務: [ test_old_tmp_is_deleted_and_recent_tmp_is_kept: 60分以上前の.tmpだけ消え、60分未満は残ることを確かめる ]
#   処理: [ 1: 古い.tmpと新しい.tmpを作る 2: auto_cleanup を実行する 3: 古い方だけ消えたことを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_old_tmp_is_deleted_and_recent_tmp_is_kept(tmp_path: Path) -> None:
    old = tmp_path / "teacher-cache" / "old.png.tmp"
    recent = tmp_path / "teacher-cache" / "recent.png.tmp"
    _write(old, b"partial", mtime=OLD)
    _write(recent, b"partial", mtime=RECENT)

    result = auto_cleanup(tmp_path, pid_alive=lambda pid: False, now=NOW)

    assert not old.exists()
    assert recent.exists()
    assert [Path(d["path"]).name for d in result["deleted"]] == ["old.png.tmp"]


# {
#   責務: [ test_dead_pid_lock_is_deleted_and_live_pid_lock_is_kept: 動いていないPIDのロックだけ消えることを確かめる ]
#   処理: [ 1: 死んだPIDと生きたPIDのロックを別フォルダに作る 2: auto_cleanup を実行する 3: 死んだ方だけ消えたことを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_dead_pid_lock_is_deleted_and_live_pid_lock_is_kept(tmp_path: Path) -> None:
    dead = tmp_path / "dead" / "run.lock"
    live = tmp_path / "live" / "run.lock"
    _write(dead, f"{DEAD_PID}:tok".encode("ascii"), mtime=OLD)
    _write(live, f"{os.getpid()}:tok".encode("ascii"), mtime=OLD)

    result = auto_cleanup(tmp_path, pid_alive=lambda pid: pid != DEAD_PID, now=NOW)

    assert not dead.exists()
    assert live.exists()
    assert len(result["deleted"]) == 1


# {
#   責務: [ test_recent_tmp_and_live_lock_are_kept_by_collect: 候補の段階で60分未満の.tmpと生きたロックが外れることを確かめる ]
#   処理: [ 1: 60分未満の.tmpと生きたロックを作る 2: collect_auto_targets の結果が空であることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_recent_tmp_and_live_lock_are_kept_by_collect(tmp_path: Path) -> None:
    _write(tmp_path / "a.tmp", b"p", mtime=RECENT)
    _write(tmp_path / "run.lock", f"{os.getpid()}:tok".encode("ascii"), mtime=OLD)

    assert collect_auto_targets(tmp_path, pid_alive=lambda pid: True, now=NOW) == []


# {
#   責務: [ test_protected_files_are_never_deleted: 画像・モデル・学習データ・完成キャッシュ・失敗の記録・状態・run.lock.guardが消えないことを確かめる ]
#   処理: [ 1: 保護対象を作り古い時刻にする 2: 死んだPIDを注入して auto_cleanup を実行する 3: 全て残ることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_protected_files_are_never_deleted(tmp_path: Path) -> None:
    keep = _keep_set(tmp_path)

    auto_cleanup(tmp_path, pid_alive=lambda pid: False, now=NOW)

    for path in keep:
        assert path.exists(), f"消えてはいけないファイルが消えました: {path.name}"


# {
#   責務: [ test_cleanup_log_records_relative_paths_without_absolute_root: 記録が1行1件で、絶対パスを含まないことを確かめる ]
#   処理: [ 1: 古い.tmpを作る 2: auto_cleanup を実行する 3: 記録の行数と内容（相対パス・絶対パスなし）を確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_cleanup_log_records_relative_paths_without_absolute_root(tmp_path: Path) -> None:
    _write(tmp_path / "teacher-cache" / "x.tmp", b"abc", mtime=OLD)

    auto_cleanup(tmp_path, pid_alive=lambda pid: False, now=NOW)

    lines = (tmp_path / CLEANUP_LOG).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    stamp, action, rel, size, reason = lines[0].split("\t")
    assert action == "deleted"
    assert rel == "teacher-cache/x.tmp"
    assert size == "3"
    assert reason == "途中で止まった書き込みの残り"
    assert str(tmp_path) not in lines[0]


# {
#   責務: [ test_symlink_to_outside_is_not_followed_or_deleted: 外部へのリンクを辿らず、リンク先も消さないことを確かめる ]
#   処理: [ 1: 外側のファイルと、内側の古い.tmpリンクを作る（不可なら skip） 2: 候補を集める 3: 外側が残り、リンクは対象外であることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_symlink_to_outside_is_not_followed_or_deleted(tmp_path: Path) -> None:
    outside = tmp_path / "outside" / "target.bin"
    _write(outside, b"z" * 10, mtime=OLD)
    root = tmp_path / "root"
    root.mkdir()
    try:
        os.symlink(outside, root / "linked.tmp")
    except OSError:
        pytest.skip("シンボリックリンクを作れない環境です")

    result = auto_cleanup(root, pid_alive=lambda pid: False, now=NOW)

    assert outside.exists()
    assert (root / "linked.tmp").is_symlink()
    assert result["deleted"] == []


# {
#   責務: [ test_delete_ignores_kinds_outside_auto_list: 自動対象外の種類を delete_auto_targets に渡しても消さないことを確かめる ]
#   処理: [ 1: failed.jsonl を作る 2: 種類を failed_record として渡す 3: 残ることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_delete_ignores_kinds_outside_auto_list(tmp_path: Path) -> None:
    failed = tmp_path / "failed.jsonl"
    _write(failed, b"{}\n", mtime=OLD)
    target = {"path": str(failed), "kind": "failed_record", "bytes": 3, "reason": "x"}

    result = delete_auto_targets(tmp_path, [target], pid_alive=lambda pid: False, now=NOW)

    assert failed.exists()
    assert result["deleted"] == []
    assert result["skipped"] == 1


# {
#   責務: [ test_auto_cleanup_never_raises_and_logs_failure: 想定外の例外が起きても外へ出さず、記録に残すことを確かめる ]
#   処理: [ 1: collect_auto_targets を例外を出すものに差し替える 2: auto_cleanup を呼ぶ 3: 例外が出ず errors=1 で記録が残ることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ, monkeypatch: 差し替え用 ]
#   戻り値: [ なし ]
# }
def test_auto_cleanup_never_raises_and_logs_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*_args, **_kwargs):
        raise RuntimeError("想定外")

    monkeypatch.setattr(report, "collect_auto_targets", _boom)

    result = auto_cleanup(tmp_path, pid_alive=lambda pid: False, now=NOW)

    assert result["errors"] == 1
    log = (tmp_path / CLEANUP_LOG).read_text(encoding="utf-8")
    assert "RuntimeError" in log
    assert str(tmp_path) not in log


# {
#   責務: [ test_missing_root_returns_empty_result: 存在しないフォルダでは何もせず空の結果を返すことを確かめる ]
#   処理: [ 1: 存在しないパスで auto_cleanup を呼ぶ 2: 空の結果と記録が無いことを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_missing_root_returns_empty_result(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    result = auto_cleanup(missing, pid_alive=lambda pid: False, now=NOW)

    assert result == {"deleted": [], "skipped": 0, "errors": 0}
    assert not missing.exists()


# {
#   責務: [ test_target_replaced_after_collect_is_kept: 候補収集後に対象が別のファイルへ差し替えられたら消さないことを確かめる ]
#   処理: [ 1: 古い.tmpを作って候補を集める 2: 同じパスを別内容・別更新時刻のファイルに差し替える 3: delete_auto_targets を実行し、差し替えたファイルが残ることと見送りの記録を確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_target_replaced_after_collect_is_kept(tmp_path: Path) -> None:
    target_file = tmp_path / "teacher-cache" / "swap.png.tmp"
    _write(target_file, b"partial", mtime=OLD)
    targets = collect_auto_targets(tmp_path, pid_alive=lambda pid: False, now=NOW)
    assert len(targets) == 1

    target_file.unlink()
    _write(target_file, b"replacement-data", mtime=OLD - 100)

    result = delete_auto_targets(tmp_path, targets, pid_alive=lambda pid: False, now=NOW)

    assert target_file.exists()
    assert target_file.read_bytes() == b"replacement-data"
    assert result["deleted"] == []
    assert result["skipped"] == 1
    log = (tmp_path / CLEANUP_LOG).read_text(encoding="utf-8")
    assert "差し替えを検出のため見送り" in log
    assert str(tmp_path) not in log


# {
#   責務: [ test_target_swapped_just_before_remove_is_kept: 消す直前の条件確認の後に差し替えられても消さないことを確かめる ]
#   処理: [ 1: 古い.tmpを作って候補を集める 2: 条件確認の関数を包み、確認の直後に同じパスを別ファイルへ差し替える 3: 差し替えたファイルが残ることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ, monkeypatch: 差し替え用 ]
#   戻り値: [ なし ]
# }
def test_target_swapped_just_before_remove_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target_file = tmp_path / "x.tmp"
    _write(target_file, b"partial", mtime=OLD)
    targets = collect_auto_targets(tmp_path, pid_alive=lambda pid: False, now=NOW)
    original_still_eligible = report._still_eligible

    def _eligible_then_swap(path, kind, pid_alive, now):
        ok = original_still_eligible(path, kind, pid_alive, now)
        if path == target_file:
            target_file.unlink()
            _write(target_file, b"swapped-in", mtime=OLD - 200)
        return ok

    monkeypatch.setattr(report, "_still_eligible", _eligible_then_swap)

    result = delete_auto_targets(tmp_path, targets, pid_alive=lambda pid: False, now=NOW)

    assert target_file.read_bytes() == b"swapped-in"
    assert result["deleted"] == []
    assert "差し替えを検出のため見送り" in (tmp_path / CLEANUP_LOG).read_text(encoding="utf-8")


# {
#   責務: [ test_target_without_identity_is_not_deleted: 識別子の無い候補は確認できないため消さないことを確かめる ]
#   処理: [ 1: 古い.tmpを作る 2: identity を持たない候補を delete_auto_targets に渡す 3: 残ることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_target_without_identity_is_not_deleted(tmp_path: Path) -> None:
    target_file = tmp_path / "y.tmp"
    _write(target_file, b"partial", mtime=OLD)
    target = {"path": str(target_file), "kind": "temp_file", "bytes": 7, "reason": "x"}

    result = delete_auto_targets(tmp_path, [target], pid_alive=lambda pid: False, now=NOW)

    assert target_file.exists()
    assert result["deleted"] == []


# {
#   責務: [ test_excluded_file_is_kept: 除外に渡した古い.tmpは残り、他の古い.tmpは消えることを確かめる ]
#   処理: [ 1: 古い.tmpを2つ作る 2: 一方を別の表記で除外に渡して auto_cleanup を実行する 3: 除外した方だけ残ることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_excluded_file_is_kept(tmp_path: Path) -> None:
    listing = tmp_path / "list.tmp"
    other = tmp_path / "other.tmp"
    _write(listing, b"a.png", mtime=OLD)
    _write(other, b"partial", mtime=OLD)
    # 途中に ".." を含む表記でも、実体が同じなら除外されることを確かめる
    spelled = tmp_path / "sub" / ".." / "list.tmp"

    result = auto_cleanup(tmp_path, pid_alive=lambda pid: False, now=NOW, exclude=(spelled,))

    assert listing.exists()
    assert not other.exists()
    assert len(result["deleted"]) == 1


# {
#   責務: [ _valid_marker: 教師描画の目印として正しい state.json の中身を作る ]
#   処理: [ 1: 識別子と実行IDを持つ辞書を作る 2: UTF-8のJSONのバイト列にする ]
#   引数: [ なし ]
#   戻り値: [ data: 目印の中身のバイト列 ]
# }
def _valid_marker() -> bytes:
    return json.dumps(
        {"output_kind": TEACHER_OUTPUT_KIND, "state": "completed", "run_id": "r1"}
    ).encode("utf-8")


# {
#   責務: [ test_marker_is_trusted_only_when_valid: 目印は形式・識別子・実行IDが揃った時だけ有効と判定されることを確かめる ]
#   処理: [ 1: 状態ごとの state.json を作る（無い場合は作らない） 2: has_teacher_marker の結果を確かめる ]
#   引数: [ tmp_path: 作業場所, content: state.json の中身（Noneは無し）, expected: 期待値 ]
#   戻り値: [ なし ]
# }
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (None, False),
        (_valid_marker(), True),
        (b"{not json", False),
        (b"[1]", False),
        (b'{"state": "running", "run_id": "r"}', False),
        (b'{"output_kind": "other_app", "run_id": "r"}', False),
        (b'{"output_kind": "teacher_build", "run_id": ""}', False),
        (b'{"output_kind": "teacher_build", "run_id": 7}', False),
        (b"\xff\xfe\x00", False),
    ],
)
def test_marker_is_trusted_only_when_valid(tmp_path: Path, content, expected: bool) -> None:
    if content is not None:
        (tmp_path / TEACHER_STATE_FILE).write_bytes(content)
    assert has_teacher_marker(tmp_path) is expected


# {
#   責務: [ test_oversized_marker_is_not_read: 上限より大きい state.json は目印として読まないことを確かめる ]
#   処理: [ 1: 正しい目印に上限を超える余白を付ける 2: has_teacher_marker が False になることを確かめる ]
#   引数: [ tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_oversized_marker_is_not_read(tmp_path: Path) -> None:
    padding = b"x" * report.MARKER_MAX_BYTES
    (tmp_path / TEACHER_STATE_FILE).write_bytes(
        b'{"output_kind": "teacher_build", "run_id": "r", "pad": "' + padding + b'"}'
    )
    assert has_teacher_marker(tmp_path) is False


# {
#   責務: [ test_deeply_nested_marker_is_not_trusted: 上限内でも入れ子が極端に深い state.json を、例外を出さずに目印なしとして扱うことを確かめる ]
#   処理: [ 1: 正しい目印の run_id の中に深さ100000の入れ子を書く（上限を超えるため、サイズ超過の経路で止まる）2: 上限内の深さ30000の入れ子を書き、解析で RecursionError になる経路でも False になることを確かめる ]
#   引数: [ tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_deeply_nested_marker_is_not_trusted(tmp_path: Path) -> None:
    head = b'{"output_kind": "teacher_build", "run_id": "r", "deep": '
    deep_100000 = b"[" * 100000 + b"]" * 100000
    (tmp_path / TEACHER_STATE_FILE).write_bytes(head + deep_100000 + b"}")
    assert has_teacher_marker(tmp_path) is False

    deep_30000 = b"[" * 30000 + b"]" * 30000
    (tmp_path / TEACHER_STATE_FILE).write_bytes(head + deep_30000 + b"}")
    assert len(head + deep_30000) + 1 <= report.MARKER_MAX_BYTES
    assert has_teacher_marker(tmp_path) is False


# {
#   責務: [ test_symlink_marker_is_not_trusted: 目印がリンクの時は、中身が正しくても目印として扱わないことを確かめる ]
#   処理: [ 1: 正しい目印を別の場所に作る 2: state.json をそこへのリンクにする（作れない環境は skip） 3: has_teacher_marker が False になることを確かめる ]
#   引数: [ tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_symlink_marker_is_not_trusted(tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_bytes(_valid_marker())
    root = tmp_path / "root"
    root.mkdir()
    try:
        os.symlink(outside, root / TEACHER_STATE_FILE)
    except OSError:
        pytest.skip("シンボリックリンクを作る権限がありません")
    assert has_teacher_marker(root) is False


# {
#   責務: [ test_cleanup_without_marker_does_nothing: 目印の無い保存先では、古い.tmpに触れず片付けを始めないことを確かめる ]
#   処理: [ 1: 古い.tmpを作る 2: 目印なしで start_cleanup_thread を呼ぶ 3: スレッドが無く、片付けが呼ばれず、ファイルが残ることを確かめる ]
#   引数: [ tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_cleanup_without_marker_does_nothing(tmp_path: Path) -> None:
    root = tmp_path / "root"
    old = root / "old.png.tmp"
    _write(old, b"partial", mtime=time.time() - 7200)
    calls: list = []

    def fake(path, exclude=()):
        calls.append(path)
        return {"deleted": [], "skipped": 0, "errors": 0}

    thread = start_cleanup_thread(root, tmp_path / "project", fake)
    assert thread is None
    assert calls == []
    assert old.exists()


# {
#   責務: [ test_cleanup_with_marker_deletes_only_old_temp: 目印がある保存先では、古い.tmpだけ消えることを確かめる ]
#   処理: [ 1: 目印と古い.tmpと新しい.tmpを作る 2: 本物の片付けで start_cleanup_thread を呼び終わるまで待つ 3: 古い方だけ消えたことを確かめる ]
#   引数: [ tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_cleanup_with_marker_deletes_only_old_temp(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _write(root / TEACHER_STATE_FILE, _valid_marker())
    old = root / "old.png.tmp"
    recent = root / "recent.png.tmp"
    _write(old, b"partial", mtime=time.time() - 7200)
    _write(recent, b"partial", mtime=time.time())
    thread = start_cleanup_thread(root, tmp_path / "project")
    assert thread is not None
    thread.join(timeout=5)
    assert not old.exists()
    assert recent.exists()
    assert (root / TEACHER_STATE_FILE).exists()


# {
#   責務: [ test_marked_flag_from_caller_is_used: 呼び出し元が確かめた目印の値を、その後の state.json の書き換えに左右されずに使うことを確かめる ]
#   処理: [ 1: 目印なしで marked=True を渡すと片付けが呼ばれることを確かめる 2: 目印ありで marked=False を渡すと呼ばれないことを確かめる ]
#   引数: [ tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_marked_flag_from_caller_is_used(tmp_path: Path) -> None:
    calls: list = []

    def fake(path, exclude=()):
        calls.append(path)
        return {"deleted": [], "skipped": 0, "errors": 0}

    unmarked = tmp_path / "unmarked"
    unmarked.mkdir()
    thread = start_cleanup_thread(unmarked, tmp_path / "project", fake, marked=True)
    assert thread is not None
    thread.join(timeout=5)
    assert calls == [unmarked]

    marked = tmp_path / "marked"
    _write(marked / TEACHER_STATE_FILE, _valid_marker())
    assert start_cleanup_thread(marked, tmp_path / "project", fake, marked=False) is None
    assert calls == [unmarked]


# {
#   責務: [ test_marked_folder_under_broad_root_is_not_cleaned: 目印があっても広すぎる保存先では片付けないことを確かめる ]
#   処理: [ 1: 目印と古い.tmpを保存先に作る 2: 保存先をプロジェクトのルートと同じにして start_cleanup_thread を呼ぶ 3: 何も消えず、スレッドが無いことを確かめる ]
#   引数: [ tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_marked_folder_under_broad_root_is_not_cleaned(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write(root / TEACHER_STATE_FILE, _valid_marker())
    old = root / "old.png.tmp"
    _write(old, b"partial", mtime=time.time() - 7200)
    assert start_cleanup_thread(root, root) is None
    assert old.exists()
