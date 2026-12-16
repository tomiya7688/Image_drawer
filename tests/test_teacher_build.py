"""教師描画の停止・再開・JSON API・版の指紋を確かめる。"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from image_drawer.teacher import build

ROOT = Path(__file__).resolve().parents[1]
SIDE = 32  # 小さくして速く確かめる


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    # 共通キューの環境変数が混ざらないようにする
    monkeypatch.delenv(build.ENV_PREEMPT_FILE, raising=False)


def _make_images(folder: Path, count: int) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(count):
        path = folder / f"img{i}.png"
        Image.new("RGB", (24, 16), (i * 20 % 255, 90, 160)).save(path)
        paths.append(str(path))
    return paths


def _run_api(monkeypatch, lines):
    monkeypatch.setattr(build.sys, "stdin", lines)
    buf = io.StringIO()
    monkeypatch.setattr(build.sys, "stdout", buf)
    assert build.serve_api() == 0
    return [json.loads(line) for line in buf.getvalue().splitlines()]


def _stop_after(monkeypatch, checks: int, out: Path) -> None:
    # 指定回数の確認のあと、保存先へ停止を書く（実行中の停止を模す）
    counter = {"n": 0}
    original = build.stop_requested

    def fake(path: Path, run_id=None):
        counter["n"] += 1
        if counter["n"] > checks:
            return "user"
        return original(path, run_id)

    monkeypatch.setattr(build, "stop_requested", fake)


def test_user_stop_keeps_finished_images_and_resume_completes(tmp_path, monkeypatch):
    paths = _make_images(tmp_path / "src", 6)
    out = tmp_path / "out"
    _stop_after(monkeypatch, checks=2, out=out)
    version = build.painter_version(ROOT)
    outcome = build.run_batch(
        [(p, SIDE, str(out), version) for p in paths], 1, out, lambda _e: None
    )
    assert outcome["stopped"] == "user"
    assert outcome["remaining"] > 0
    saved = build.status(out)["made"]
    assert saved == len(outcome["results"]) > 0

    monkeypatch.undo()
    code = build.execute(paths, SIDE, out, 1, 0, lambda _e: None)
    assert code == build.EXIT_COMPLETED
    assert build.status(out)["made"] == len(paths)
    state = build.status(out)
    assert state["state"] == "completed"
    assert state["made"] == len(paths)


def test_control_file_stop_request_is_read_by_status_and_stops_run(tmp_path, monkeypatch):
    paths = _make_images(tmp_path / "src", 4)
    out = tmp_path / "out"
    build.request_stop(out)
    assert build.status(out)["stop_requested"] is True
    # 実行の開始前に書かれた停止要求は、新しい実行には効かない（再開を妨げない）
    code = build.execute(paths, SIDE, out, 1, 0, lambda _e: None)
    assert code == build.EXIT_COMPLETED
    assert build.status(out)["stop_requested"] is False


def test_queue_preempt_file_returns_exit_75(tmp_path, monkeypatch):
    paths = _make_images(tmp_path / "src", 4)
    out = tmp_path / "out"
    request = tmp_path / "preempt.json"
    request.write_text("{}", encoding="utf-8")
    monkeypatch.setenv(build.ENV_PREEMPT_FILE, str(request))
    code = build.execute(paths, SIDE, out, 1, 0, lambda _e: None)
    assert code == build.EXIT_PREEMPTED


def test_legacy_version_cache_is_reused_without_repainting(tmp_path, monkeypatch):
    paths = _make_images(tmp_path / "src", 1)
    out = tmp_path / "out"
    out.mkdir()
    data = Path(paths[0]).read_bytes()
    legacy = next(iter(build.LEGACY_PAINTER_VERSIONS))
    current = build.LEGACY_PAINTER_VERSIONS[legacy][0]
    legacy_key = build.cache_key(data, SIDE, legacy)
    (out / f"{legacy_key}.json").write_text("{}", encoding="utf-8")

    def boom(*_a, **_k):
        raise AssertionError("旧版の保存結果があるのに描いた")

    monkeypatch.setattr(build, "TeacherPainter", boom)
    record = build.paint_one((paths[0], SIDE, str(out), current))
    assert record["cached"] is True


def test_legacy_cache_is_not_reused_for_an_incompatible_current_version(tmp_path, monkeypatch):
    # 旧版と互換が確かめられていない現在版では、旧版の保存結果を使わず描き直す
    paths = _make_images(tmp_path / "src", 1)
    out = tmp_path / "out"
    out.mkdir()
    data = Path(paths[0]).read_bytes()
    legacy = next(iter(build.LEGACY_PAINTER_VERSIONS))
    legacy_key = build.cache_key(data, SIDE, legacy)
    (out / f"{legacy_key}.json").write_text("{}", encoding="utf-8")
    record = build.paint_one((paths[0], SIDE, str(out), "incompatible"))
    assert record["cached"] is False
    assert (out / f"{build.cache_key(data, SIDE, 'incompatible')}.json").exists()


def test_fingerprint_includes_drawing_json_the_painter_loads(tmp_path):
    from image_drawer.drawing.catalog import DATA_DIR

    files = {p.resolve() for p in build._fingerprint_files(ROOT)}
    for json_file in Path(DATA_DIR).glob("*.json"):
        assert json_file.resolve() in files
    # 描画用JSONの内容が変わると版が変わる
    data = tmp_path / "image_drawer" / "drawing" / "data"
    data.mkdir(parents=True)
    (data / "x.json").write_text("{}", encoding="utf-8")
    before = build.painter_version(tmp_path)
    (data / "x.json").write_text('{"a": 1}', encoding="utf-8")
    assert build.painter_version(tmp_path) != before


def test_concurrent_writes_to_same_key_use_unique_temp_files_and_do_not_collide(tmp_path):
    # 同じ保存先への並行書込みで、固定名の一時ファイルを共有しない
    import threading

    target = tmp_path / ("a" * 24 + ".json")
    seen: list[str] = []
    original_replace = build.os.replace

    def spy(src, dst):
        seen.append(Path(src).name)
        return original_replace(src, dst)

    build.os.replace = spy
    errors: list[BaseException] = []

    def write(i: int) -> None:
        try:
            build._write_json(target, {"n": i})
        except BaseException as exc:  # スレッド内の失敗を取りこぼさず、あとで検査する
            errors.append(exc)

    try:
        threads = [threading.Thread(target=write, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        build.os.replace = original_replace
    assert errors == []  # 8本とも例外なく書けた
    assert len(set(seen)) == 8  # 再試行で同じ名前が複数回出てもよいが、8本とも別名
    assert json.loads(target.read_text(encoding="utf-8"))["n"] in range(8)
    assert [p.name for p in tmp_path.iterdir()] == [target.name]


def test_temp_file_is_removed_when_write_fails(tmp_path, monkeypatch):
    def boom(*_a, **_k):
        raise OSError("replace failed")

    monkeypatch.setattr(build.os, "replace", boom)
    with pytest.raises(OSError):
        build._write_json(tmp_path / "x.json", {"a": 1})
    assert list(tmp_path.iterdir()) == []


def test_stop_before_first_submit_returns_without_painting(tmp_path):
    # 最初の画像を投入する前に停止要求が出ていれば、何も描かない
    paths = _make_images(tmp_path / "src", 3)
    out = tmp_path / "out"
    out.mkdir()
    build.request_stop(out)  # 実行がまだ無い状態で書いた要求は、実行IDなし（None）の実行に効く
    outcome = build.run_batch([(p, SIDE, str(out), "v") for p in paths], 1, out, lambda _e: None)
    assert outcome["stopped"] == "user"
    assert outcome["results"] == [] and outcome["remaining"] == 3
    assert build.status(out)["made"] == 0


def test_stop_requests_are_written_to_a_separate_file_per_run_id(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    # 古い実行 R1 を見て書かれた停止要求は、新しい実行 R2 には効かない
    build._write_json(out / build.STATE_FILE, {"state": "completed", "run_id": "R1"})
    build.request_stop(out)
    assert build.control_path(out, "R1").exists()
    assert build.stop_requested(out, "R1") == "user"
    assert build.stop_requested(out, "R2") is None
    # R2 の開始後に書かれた要求は別の宛先へ書かれ、R1 向けの要求を上書きも消去もしない
    build._write_json(out / build.STATE_FILE, {"state": "running", "run_id": "R2"})
    build.request_stop(out)
    assert build.control_path(out, "R2") != build.control_path(out, "R1")
    assert build.stop_requested(out, "R2") == "user"
    assert build.stop_requested(out, "R1") == "user"
    assert build.status(out)["stop_requested"] is True


def test_stop_destination_depends_on_each_output_folder(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    build.request_stop(first)
    assert build.status(first)["stop_requested"] is True
    assert not second.exists()  # 別の保存先へは何も書かない


def test_stop_written_right_after_begin_run_reaches_that_run(tmp_path):
    # 受理（begin_run）の直後に書かれた停止は、その実行IDの宛先へ届き、描画を始めずに止める
    paths = _make_images(tmp_path / "src", 3)
    out = tmp_path / "out"
    handle = build.begin_run(paths, SIDE, out, 1, 0)
    assert build.status(out)["state"] == "running"
    build.request_stop(out)
    assert build.control_path(out, handle.run_id).exists()
    assert build.finish_run(handle, lambda _e: None) == build.EXIT_STOPPED
    assert build.status(out)["made"] == 0
    assert not (out / build.LOCK_FILE).exists()


def test_begin_run_removes_stop_requests_for_other_runs_only(tmp_path):
    paths = _make_images(tmp_path / "src", 1)
    out = tmp_path / "out"
    build.request_stop(out)  # 実行IDなし（none）向け
    stale = build.control_path(out, None)
    assert stale.exists()
    handle = build.begin_run(paths, SIDE, out, 1, 0)
    assert not stale.exists()
    build.request_stop(out)
    assert build.control_path(out, handle.run_id).exists()
    build.finish_run(handle, lambda _e: None)


def test_stop_arriving_after_start_is_not_deleted_by_execute(tmp_path, monkeypatch):
    # 実行の開始後（state.json が running）に届いた停止は、最初の確認で見つかり止まる
    paths = _make_images(tmp_path / "src", 3)
    out = tmp_path / "out"
    original = build.run_batch

    def run_batch_with_stop(jobs, workers, out_dir, emit, run_id=None):
        build.request_stop(out_dir)  # run_batch 呼出し時点では state.json は running
        return original(jobs, workers, out_dir, emit, run_id)

    monkeypatch.setattr(build, "run_batch", run_batch_with_stop)
    code = build.execute(paths, SIDE, out, 1, 0, lambda _e: None)
    assert code == build.EXIT_STOPPED
    assert build.status(out)["made"] == 0


def test_stop_control_file_is_published_atomically(tmp_path, monkeypatch):
    # control ファイルは一意な一時ファイルへ書いてから置換する
    names: list[str] = []
    original = build.os.replace
    monkeypatch.setattr(
        build.os, "replace", lambda s, d: (names.append(Path(s).name), original(s, d))[1]
    )
    build.request_stop(tmp_path)
    target = build.control_path(tmp_path, None)
    assert names and names[0] != target.name and names[0].endswith(".tmp")
    assert json.loads(target.read_text(encoding="utf-8"))["command"] == "stop"


def test_stale_lock_reclaim_is_serialized_by_guard(tmp_path, monkeypatch):
    # 古いロックの確認から削除・作成までの間は、他の取得処理が入れない（ガードが取れない）
    lock = tmp_path / build.LOCK_FILE
    lock.write_text("999999999:old", encoding="ascii")
    probes: list[str] = []
    real_alive = build._pid_alive

    def alive(pid):
        try:
            with build._lock_guard(lock, timeout=0.05):
                probes.append("entered")
        except TimeoutError:
            probes.append("blocked")
        return real_alive(pid)

    monkeypatch.setattr(build, "_pid_alive", alive)
    token = build._acquire_lock(lock)
    assert probes == ["blocked"]
    assert token in lock.read_text(encoding="ascii")


def test_release_removes_only_own_lock(tmp_path):
    lock = tmp_path / build.LOCK_FILE
    mine = build._acquire_lock(lock)
    # 自分のロックが回収され、別の実行が新しく作ったものに置き換わった
    lock.write_text("1:other", encoding="ascii")
    build._release_lock(lock, mine)
    assert lock.exists()
    build._release_lock(lock, "other")
    assert not lock.exists()


def test_api_accepts_status_and_stop_while_run_is_executing(tmp_path, monkeypatch):
    paths = _make_images(tmp_path / "src", 4)
    listing = tmp_path / "list.txt"
    listing.write_text("\n".join(paths) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    import threading

    started, stop_sent = threading.Event(), threading.Event()
    original = build.stop_requested
    calls = {"n": 0}

    def gate(path, run_id=None):
        calls["n"] += 1
        if calls["n"] == 2:  # 1枚目を終えた直後（run は実行中）
            started.set()
            assert stop_sent.wait(30)
        return original(path, run_id)

    monkeypatch.setattr(build, "stop_requested", gate)

    def lines():
        yield (
            json.dumps({"cmd": "run", "list": str(listing), "out": str(out), "side": SIDE, "id": 7})
            + "\n"
        )
        assert started.wait(30)
        yield json.dumps({"cmd": "status", "out": str(out)}) + "\n"
        yield json.dumps({"cmd": "stop", "out": str(out)}) + "\n"
        stop_sent.set()  # stop の応答を返したあとで、run を先へ進める
        yield json.dumps({"cmd": "quit"}) + "\n"

    events = _run_api(monkeypatch, lines())
    assert [e["event"] for e in events] == ["status", "stop_requested", "run"]
    assert events[0]["state"] == "running"
    assert events[2]["id"] == 7
    assert events[2]["code"] == build.EXIT_STOPPED
    assert 0 < events[2]["summary"]["done"] < 4


@pytest.mark.parametrize("bad", ["Infinity", "NaN", "-Infinity", '"x"', "null", "1e999", "true"])
def test_api_run_with_non_finite_numbers_returns_error_and_keeps_serving(
    tmp_path, monkeypatch, bad
):
    paths = _make_images(tmp_path / "src", 1)
    listing = tmp_path / "list.txt"
    listing.write_text(paths[0] + "\n", encoding="utf-8")
    out = tmp_path / "out"
    stdin = io.StringIO(
        '{"cmd": "run", "list": %s, "out": %s, "workers": %s}\n'
        % (json.dumps(str(listing)), json.dumps(str(out)), bad)
        + '{"cmd": "run", "list": %s, "out": %s, "side": %s}\n'
        % (json.dumps(str(listing)), json.dumps(str(out)), bad)
        + '{"cmd": "run", "list": %s, "out": %s, "limit": %s}\n'
        % (json.dumps(str(listing)), json.dumps(str(out)), bad)
        + '{"cmd": "status", "out": %s}\n' % json.dumps(str(out))
    )
    events = _run_api(monkeypatch, stdin)
    assert [e["event"] for e in events] == ["error", "error", "error", "status"]
    assert not out.exists() or build.status(out)["made"] == 0


def test_fingerprint_covers_every_module_imported_by_the_painter():
    # 描画の依存（import の閉包）が指紋の対象に入っていることを確かめる。取りこぼしは結果の取り違えになる。
    import ast

    package = ROOT / "image_drawer"
    covered = [ROOT / p for p in build.PAINTER_FINGERPRINT_PATHS]

    def module_file(name: str) -> Path | None:
        rel = Path(*name.split("."))
        for candidate in (ROOT / rel.with_suffix(".py"), ROOT / rel / "__init__.py"):
            if candidate.exists():
                return candidate
        return None

    def imports_of(path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names: set[str] = set()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("image_drawer")
            ):
                names.add(node.module)
            if isinstance(node, ast.Import):
                names.update(a.name for a in node.names if a.name.startswith("image_drawer"))
        return names

    todo = ["image_drawer.teacher.painter"]
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        file = module_file(name)
        if file is None:
            continue
        for dep in imports_of(file):
            todo.append(dep)
    missing = []
    for name in seen:
        file = module_file(name)
        if file is None:
            continue
        if not any(file == c or c in file.parents for c in covered):
            missing.append(name)
    assert missing == [], f"指紋の対象に入っていない描画の依存: {missing}"
    assert package.is_dir()


def test_api_run_status_stop_and_errors(tmp_path, monkeypatch):
    paths = _make_images(tmp_path / "src", 2)
    listing = tmp_path / "list.txt"
    listing.write_text("\n".join(paths) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    # run は別スレッドで実行され応答が非同期になるため、run の完了後に status・stop を送る
    run = {"cmd": "run", "list": str(listing), "out": str(out), "side": SIDE, "workers": 1}
    events = _run_api(monkeypatch, io.StringIO(json.dumps(run) + "\n"))
    assert [e["event"] for e in events] == ["run"]
    assert events[0]["code"] == build.EXIT_COMPLETED
    # 不正なJSONを quit より前に置き、そのあとの status にも応答することを確かめる
    stdin = (
        json.dumps({"cmd": "status", "out": str(out)})
        + "\n{bad\n"
        + json.dumps({"cmd": "stop", "out": str(out)})
        + "\n"
        + json.dumps({"cmd": "bogus"})
        + "\n"
        + json.dumps({"cmd": "status", "out": str(out)})
        + "\n"
        + json.dumps({"cmd": "quit"})
        + "\n"
    )
    events = _run_api(monkeypatch, io.StringIO(stdin))
    assert [e["event"] for e in events] == [
        "status",
        "error",
        "stop_requested",
        "error",
        "status",
    ]
    assert events[4]["stop_requested"] is True
    assert events[0]["made"] == 2
    assert build.status(out)["stop_requested"] is True


def test_main_routes_queue_style_arguments_to_build(tmp_path):
    paths = _make_images(tmp_path / "src", 2)
    listing = tmp_path / "list.txt"
    listing.write_text("\n".join(paths) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    code = build.main(["--list", str(listing), "--out", str(out), "--side", str(SIDE)])
    assert code == build.EXIT_COMPLETED
    assert build.status(out)["made"] == 2
    assert build.main(["stop", "--out", str(out)]) == 0
    assert build.status(out)["stop_requested"] is True


def test_second_run_on_same_output_is_refused_and_keeps_stop_request(tmp_path):
    # 実行中の保存先で二つ目を始めると、停止要求を消さずに拒否する
    paths = _make_images(tmp_path / "src", 1)
    out = tmp_path / "out"
    out.mkdir()
    import os as _os

    (out / build.LOCK_FILE).write_text(str(_os.getpid()), encoding="ascii")  # 生きている持ち主
    build.request_stop(out)
    import pytest as _pytest

    with _pytest.raises(RuntimeError):
        build.execute(paths, SIDE, out, 1, 0, lambda _e: None)
    assert build.status(out)["stop_requested"] is True
    assert not (out / build.STATE_FILE).exists() or build.status(out)["state"] != "running"


def test_lock_is_released_after_a_normal_run(tmp_path):
    paths = _make_images(tmp_path / "src", 1)
    out = tmp_path / "out"
    assert build.execute(paths, SIDE, out, 1, 0, lambda _e: None) == build.EXIT_COMPLETED
    assert not (out / build.LOCK_FILE).exists()


def test_stale_lock_from_dead_process_is_recovered(tmp_path):
    # 異常終了で残ったロック（死んだPID）は外して、そのまま描き直せる
    paths = _make_images(tmp_path / "src", 1)
    out = tmp_path / "out"
    out.mkdir()
    (out / build.LOCK_FILE).write_text("999999999", encoding="ascii")
    assert build.execute(paths, SIDE, out, 1, 0, lambda _e: None) == build.EXIT_COMPLETED
    assert not (out / build.LOCK_FILE).exists()


def test_api_bad_run_command_returns_error_and_keeps_serving(tmp_path, monkeypatch):
    out = tmp_path / "out"
    stdin = '{"cmd": "run"}\n{"cmd": "status", "out": "%s"}\n{"cmd": "quit"}\n' % out.as_posix()
    monkeypatch.setattr(build.sys, "stdin", io.StringIO(stdin))
    buf = io.StringIO()
    monkeypatch.setattr(build.sys, "stdout", buf)
    assert build.serve_api() == 0
    events = [json.loads(line) for line in buf.getvalue().splitlines()]
    assert events[0]["event"] == "error"
    assert events[1]["event"] == "status"


def test_api_stop_sent_right_after_run_is_not_lost(tmp_path, monkeypatch):
    # run の直後に送られた stop は、描画の開始前でも、その run の実行IDの宛先へ届く
    import threading

    paths = _make_images(tmp_path / "src", 3)
    listing = tmp_path / "list.txt"
    listing.write_text("\n".join(paths) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    stop_written = threading.Event()
    original_stop, original_batch = build.request_stop, build.run_batch

    def request_stop(path):
        original_stop(path)
        stop_written.set()

    def run_batch(*args, **kwargs):
        assert stop_written.wait(30)  # stop の書込みを待ってから描画の確認へ進める
        return original_batch(*args, **kwargs)

    monkeypatch.setattr(build, "request_stop", request_stop)
    monkeypatch.setattr(build, "run_batch", run_batch)
    stdin = (
        json.dumps({"cmd": "run", "list": str(listing), "out": str(out), "side": SIDE, "id": 3})
        + "\n"
        + json.dumps({"cmd": "stop", "out": str(out)})
        + "\n"
    )
    events = _run_api(monkeypatch, io.StringIO(stdin))
    run = next(e for e in events if e["event"] == "run")
    assert run["id"] == 3 and run["code"] == build.EXIT_STOPPED
    assert build.status(out)["made"] == 0


def test_lock_is_published_with_owner_and_no_empty_lock_remains(tmp_path, monkeypatch):
    lock = tmp_path / build.LOCK_FILE
    seen: list[str] = []
    original = build.os.replace

    def spy(src, dst):
        if Path(dst) == lock:
            seen.append(Path(src).read_text(encoding="ascii"))  # 公開の前に所有者が書き終わっている
        return original(src, dst)

    monkeypatch.setattr(build.os, "replace", spy)
    token = build._acquire_lock(lock)
    assert seen and token in seen[0] and seen[0].startswith(str(build.os.getpid()))
    build._release_lock(lock, token)
    # 書込みに失敗しても、空のロックも一時ファイルも残らない
    monkeypatch.setattr(
        build.Path, "write_text", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full"))
    )
    with pytest.raises(OSError):
        build._acquire_lock(lock)
    monkeypatch.undo()
    assert not lock.exists()
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


def test_all_images_failing_exits_nonzero_and_records_failed_state(tmp_path):
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    out = tmp_path / "out"
    code = build.execute([str(bad)], SIDE, out, 1, 0, lambda _e: None)
    assert code == build.EXIT_FAILED != build.EXIT_COMPLETED
    assert build.status(out)["state"] == "failed"
    assert not (out / build.LOCK_FILE).exists()


def test_partial_failure_with_saved_images_still_completes(tmp_path):
    good = _make_images(tmp_path / "src", 1)
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    out = tmp_path / "out"
    assert (
        build.execute([*good, str(bad)], SIDE, out, 1, 0, lambda _e: None) == build.EXIT_COMPLETED
    )


def test_queue_preempt_takes_priority_over_user_stop(tmp_path, monkeypatch):
    out = tmp_path / "out"
    build.request_stop(out)
    request = tmp_path / "preempt.json"
    request.write_text("{}", encoding="utf-8")
    monkeypatch.setenv(build.ENV_PREEMPT_FILE, str(request))
    assert build.stop_requested(out, None) == "queue"


def test_stop_does_not_start_second_image_with_one_worker(tmp_path, monkeypatch):
    # workers=1 は同時に1枚だけ投入するので、停止を検出した後に2枚目へ着手しない（保存は1枚だけ）
    paths = _make_images(tmp_path / "src", 4)
    out = tmp_path / "out"
    _stop_after(monkeypatch, checks=1, out=out)
    outcome = build.run_batch([(p, SIDE, str(out), "v") for p in paths], 1, out, lambda _e: None)
    assert outcome["stopped"] == "user"
    assert len(outcome["results"]) == 1
    assert outcome["remaining"] == 3
    assert build.status(out)["made"] == 1


def test_stop_cancels_submitted_but_unstarted_futures(tmp_path, monkeypatch):
    # 2枚を投入し、1枚目だけ終わり、2枚目は着手前の Future として残す。取消が効かないと wait が戻らない
    from concurrent.futures import Future

    submitted: list[Future] = []

    class FakePool:
        def __init__(self, max_workers=None):
            assert max_workers == 2  # workers=2 なら同時投入は2枚

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def submit(self, fn, job):
            fut: Future = Future()
            if not submitted:
                fut.set_result(fn(job))  # 1枚目は完了済み
            submitted.append(fut)  # 2枚目は未着手（PENDING）のまま
            return fut

    paths = _make_images(tmp_path / "src", 4)
    out = tmp_path / "out"
    monkeypatch.setattr(build, "ProcessPoolExecutor", FakePool)
    _stop_after(monkeypatch, checks=1, out=out)
    outcome = build.run_batch([(p, SIDE, str(out), "v") for p in paths], 2, out, lambda _e: None)
    assert len(submitted) == 2 and submitted[1].cancelled()
    assert outcome["stopped"] == "user"
    assert len(outcome["results"]) == 1
    assert outcome["remaining"] == 3


def test_failed_file_error_still_writes_final_state_and_releases_lock(tmp_path):
    paths = _make_images(tmp_path / "src", 1)
    out = tmp_path / "out"
    out.mkdir()
    (out / build.FAILED_FILE).mkdir()  # failed.jsonl を開けない（ディレクトリ）
    with pytest.raises(OSError):
        build.execute(paths, SIDE, out, 1, 0, lambda _e: None)
    assert build.status(out)["state"] == "error"  # 完了とも running とも記録しない
    assert not (out / build.LOCK_FILE).exists()


def test_api_survives_deeply_nested_json(tmp_path, monkeypatch):
    out = tmp_path / "out"
    deep = "[" * 100000 + "]" * 100000
    stdin = deep + "\n" + json.dumps({"cmd": "status", "out": str(out)}) + "\n"
    events = _run_api(monkeypatch, io.StringIO(stdin))
    assert [e["event"] for e in events] == ["error", "status"]


def test_rejected_run_response_carries_id(tmp_path, monkeypatch):
    paths = _make_images(tmp_path / "src", 1)
    listing = tmp_path / "list.txt"
    listing.write_text(paths[0] + "\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    (out / build.LOCK_FILE).write_text(str(build.os.getpid()), encoding="ascii")  # 生きている持ち主
    run = {"cmd": "run", "list": str(listing), "out": str(out), "side": SIDE, "id": 11}
    events = _run_api(monkeypatch, io.StringIO(json.dumps(run) + "\n"))
    assert events[0]["event"] == "error" and events[0]["id"] == 11
    # 実行中の2件目の run の拒否にも id が付く
    import threading

    gate = threading.Event()
    original = build.run_batch

    def slow(*args, **kwargs):
        assert gate.wait(30)
        return original(*args, **kwargs)

    monkeypatch.setattr(build, "run_batch", slow)
    other = tmp_path / "out2"
    first = {**run, "out": str(other), "id": 1}
    second = {**run, "out": str(other), "id": 2}

    def lines():
        yield json.dumps(first) + "\n"
        yield json.dumps(second) + "\n"
        gate.set()

    events = _run_api(monkeypatch, lines())
    rejected = next(e for e in events if e["event"] == "error")
    assert rejected["id"] == 2 and "実行中" in rejected["message"]
    assert next(e for e in events if e["event"] == "run")["id"] == 1


@pytest.mark.parametrize("bad_id", ["1e999", "-1e999", "1.5", '"7"', "true", "null"])
def test_api_rejects_non_integer_ids_without_echoing_them(tmp_path, monkeypatch, bad_id):
    paths = _make_images(tmp_path / "src", 1)
    listing = tmp_path / "list.txt"
    listing.write_text(paths[0] + "\n", encoding="utf-8")
    out = tmp_path / "out"
    stdin = '{"cmd": "run", "list": %s, "out": %s, "id": %s}\n' % (
        json.dumps(str(listing)),
        json.dumps(str(out)),
        bad_id,
    )
    monkeypatch.setattr(build.sys, "stdin", io.StringIO(stdin))
    buf = io.StringIO()
    monkeypatch.setattr(build.sys, "stdout", buf)
    assert build.serve_api() == 0
    text = buf.getvalue()
    assert "Infinity" not in text and "NaN" not in text
    (event,) = [json.loads(line) for line in text.splitlines()]
    assert event["event"] == "error" and "id" not in event
    assert not out.exists()  # 拒否した run は何も始めない


def test_non_object_state_and_control_json_do_not_break_stop_and_status(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / build.STATE_FILE).write_text("[1]", encoding="utf-8")
    build.request_stop(out)  # 実行IDが読めなくても例外にしない
    assert build.status(out)["state"] == "none"
    (out / build.control_path(out, None).name).write_text("[1]", encoding="utf-8")
    assert build.stop_requested(out, None) is None
    (out / build.STATE_FILE).write_text('{"state": 3, "run_id": 7}', encoding="utf-8")
    assert build.status(out)["state"] == "none"


def test_request_stop_with_explicit_run_id_ignores_state_json(tmp_path):
    out = tmp_path / "out"
    build.request_stop(out, "aaa")
    assert build.control_path(out, "aaa").exists()
    assert not build.control_path(out, "bbb").exists()


def test_start_event_failure_marks_error_and_releases_lock(tmp_path):
    paths = _make_images(tmp_path / "src", 1)
    out = tmp_path / "out"

    def broken_emit(_event):
        raise BrokenPipeError("stdout closed")

    with pytest.raises(BrokenPipeError):
        build.execute(paths, SIDE, out, 1, 0, broken_emit)
    assert build.status(out)["state"] == "error"
    assert not (out / build.LOCK_FILE).exists()


def test_thread_start_failure_in_api_marks_error_and_is_not_joined(tmp_path, monkeypatch):
    paths = _make_images(tmp_path / "src", 1)
    listing = tmp_path / "list.txt"
    listing.write_text(paths[0] + "\n", encoding="utf-8")
    out = tmp_path / "out"

    def no_thread(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(build.threading.Thread, "start", no_thread)
    run = {"cmd": "run", "list": str(listing), "out": str(out), "side": SIDE, "id": 5}
    # quit/EOF の時に未起動のスレッドを join して落ちない
    events = _run_api(monkeypatch, io.StringIO(json.dumps(run) + "\n"))
    assert events[0]["event"] == "error" and events[0]["id"] == 5
    assert build.status(out)["state"] == "error"
    assert not (out / build.LOCK_FILE).exists()


def test_unreleasable_lock_is_not_reported_as_success(tmp_path, monkeypatch):
    paths = _make_images(tmp_path / "src", 1)
    out = tmp_path / "out"
    monkeypatch.setattr(build, "_release_lock", lambda *_a: False)
    code = build.execute(paths, SIDE, out, 1, 0, lambda _e: None)
    assert code == build.EXIT_FAILED != build.EXIT_COMPLETED


def test_release_lock_reports_unreadable_owner(tmp_path, monkeypatch):
    lock = tmp_path / build.LOCK_FILE
    token = build._acquire_lock(lock)
    original = build.Path.read_text

    def unreadable(self, *a, **k):
        if self == lock:
            raise PermissionError("denied")
        return original(self, *a, **k)

    monkeypatch.setattr(build.Path, "read_text", unreadable)
    assert build._release_lock(lock, token) is False
    monkeypatch.undo()
    assert build._release_lock(lock, token) is True and not lock.exists()
