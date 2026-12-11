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


def _stop_after(monkeypatch, checks: int, out: Path) -> None:
    # 指定回数の確認のあと、保存先へ停止を書く（実行中の停止を模す）
    counter = {"n": 0}
    original = build.stop_requested

    def fake(path: Path):
        counter["n"] += 1
        if counter["n"] > checks:
            return "user"
        return original(path)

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
    # 停止が残っている状態で描き始めると、実行の開始時に消して描く（再開を妨げない）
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
    legacy_key = build.cache_key(data, SIDE, build.LEGACY_PAINTER_VERSIONS[0])
    (out / f"{legacy_key}.json").write_text("{}", encoding="utf-8")

    def boom(*_a, **_k):
        raise AssertionError("旧版の保存結果があるのに描いた")

    monkeypatch.setattr(build, "TeacherPainter", boom)
    record = build.paint_one((paths[0], SIDE, str(out), "new"))
    assert record["cached"] is True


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
    commands = [
        {"cmd": "run", "list": str(listing), "out": str(out), "side": SIDE, "workers": 1},
        {"cmd": "status", "out": str(out)},
        {"cmd": "stop", "out": str(out)},
        {"cmd": "bogus"},
        {"cmd": "quit"},
    ]
    stdin = "".join(json.dumps(c) + "\n" for c in commands) + "{bad\n"
    monkeypatch.setattr(build.sys, "stdin", io.StringIO(stdin))
    buf = io.StringIO()
    monkeypatch.setattr(build.sys, "stdout", buf)
    assert build.serve_api() == 0
    events = [json.loads(line) for line in buf.getvalue().splitlines()]
    kinds = [e["event"] for e in events]
    assert kinds == ["run", "status", "stop_requested", "error"]
    assert events[0]["code"] == build.EXIT_COMPLETED
    assert events[1]["made"] == 2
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
