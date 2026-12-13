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
    try:
        threads = [
            threading.Thread(target=build._write_json, args=(target, {"n": i})) for i in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        build.os.replace = original_replace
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


def test_stop_request_after_start_is_kept_and_stale_one_is_ignored(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    # 古い実行 R1 を見て書かれた停止要求は、新しい実行 R2 には効かない
    build._write_json(out / build.STATE_FILE, {"state": "completed", "run_id": "R1"})
    build.request_stop(out)
    assert build.stop_requested(out, "R1") == "user"
    assert build.stop_requested(out, "R2") is None
    # R2 の開始後に書かれた要求は、R2 に効く（開始時に消されない）
    build._write_json(out / build.STATE_FILE, {"state": "running", "run_id": "R2"})
    build.request_stop(out)
    assert build.stop_requested(out, "R2") == "user"
    assert build.status(out)["stop_requested"] is True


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
    # control.json は一意な一時ファイルへ書いてから置換する
    names: list[str] = []
    original = build.os.replace
    monkeypatch.setattr(
        build.os, "replace", lambda s, d: (names.append(Path(s).name), original(s, d))[1]
    )
    build.request_stop(tmp_path)
    assert names and names[0] != build.CONTROL_FILE and names[0].endswith(".tmp")
    assert (
        json.loads((tmp_path / build.CONTROL_FILE).read_text(encoding="utf-8"))["command"] == "stop"
    )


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
    commands = [
        {"cmd": "status", "out": str(out)},
        {"cmd": "stop", "out": str(out)},
        {"cmd": "bogus"},
        {"cmd": "quit"},
    ]
    stdin = "".join(json.dumps(c) + "\n" for c in commands) + "{bad\n"
    events = _run_api(monkeypatch, io.StringIO(stdin))
    assert [e["event"] for e in events] == ["status", "stop_requested", "error"]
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
