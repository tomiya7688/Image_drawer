"""教師描画画面の操作（開始・停止・状態）と、CLIからの呼び出しを確かめる。画面は作らない。"""

from __future__ import annotations

import threading
import time
from pathlib import Path

from PIL import Image

from image_drawer.dataset.cli import main as dataset_main  # image-drawer-dataset の入口
from image_drawer.gui.teacher_build import TeacherBuildModel
from image_drawer.teacher import build

SIDE = 32


def _listing(tmp_path: Path, count: int) -> Path:
    folder = tmp_path / "src"
    folder.mkdir()
    paths = []
    for i in range(count):
        path = folder / f"img{i}.png"
        Image.new("RGB", (24, 16), (i * 30 % 255, 80, 150)).save(path)
        paths.append(str(path))
    listing = tmp_path / "list.txt"
    listing.write_text("\n".join(paths) + "\n", encoding="utf-8")
    return listing


def _wait_finished(model: TeacherBuildModel) -> dict:
    deadline = time.time() + 120
    while time.time() < deadline:
        event = model.events.get(timeout=120)
        if event.get("event") in ("finished", "error"):
            return event
    raise AssertionError("描画が終わらなかった")


def test_model_start_runs_in_background_and_reports_completion(tmp_path):
    listing = _listing(tmp_path, 2)
    out = tmp_path / "out"
    model = TeacherBuildModel()
    assert model.start(listing, out, SIDE, 1) is True
    assert _wait_finished(model) == {"event": "finished", "code": build.EXIT_COMPLETED}
    assert model.status(out)["made"] == 2


def test_model_stop_writes_request_that_the_run_honours(tmp_path):
    out = tmp_path / "out"
    model = TeacherBuildModel()
    model.stop(out)
    assert model.status(out)["stop_requested"] is True


def test_dataset_cli_teacher_status_and_stop(tmp_path, capsys):
    out = tmp_path / "out"
    assert dataset_main(["teacher", "stop", "--out", str(out)]) == 0
    capsys.readouterr()
    assert dataset_main(["teacher", "status", "--out", str(out)]) == 0
    assert '"stop_requested": true' in capsys.readouterr().out


def test_model_stop_targets_the_output_folder_used_at_start(tmp_path, monkeypatch):
    # 実行中に保存先の欄を書き換えても、停止は開始した実行の保存先へ届く
    listing = _listing(tmp_path, 3)
    out, other = tmp_path / "out", tmp_path / "other"
    model = TeacherBuildModel()
    gate = threading.Event()
    original = build.run_batch

    def held(*args, **kwargs):
        assert gate.wait(60)  # 描画を待たせ、実行中であることを固定する
        return original(*args, **kwargs)

    monkeypatch.setattr(build, "run_batch", held)
    assert model.start(listing, out, SIDE, 1) is True
    assert model.running() is True
    model.stop(other)  # 欄は別の場所に書き換えられている
    assert model.running() is True  # 停止要求だけでは終わっていない
    gate.set()
    assert _wait_finished(model) == {"event": "finished", "code": build.EXIT_STOPPED}
    assert not other.exists()
    assert model.status(out)["stop_requested"] is True


def test_model_stop_is_pinned_to_run_id_obtained_at_start(tmp_path, monkeypatch):
    # state.json の実行IDが別の実行に変わっても、停止は開始した実行のIDへ届く
    listing = _listing(tmp_path, 1)
    out = tmp_path / "out"
    model = TeacherBuildModel()
    gate = threading.Event()
    original = build.run_batch

    def held(*args, **kwargs):
        assert gate.wait(60)
        return original(*args, **kwargs)

    monkeypatch.setattr(build, "run_batch", held)
    assert model.start(listing, out, SIDE, 1) is True
    own = model.run_id
    assert own
    build._write_json(out / build.STATE_FILE, {"state": "running", "run_id": "other-run"})
    model.stop()
    assert build.control_path(out, own).exists()
    assert not build.control_path(out, "other-run").exists()
    gate.set()
    _wait_finished(model)


def test_model_thread_start_failure_releases_lock_and_marks_error(tmp_path, monkeypatch):
    listing = _listing(tmp_path, 1)
    out = tmp_path / "out"
    model = TeacherBuildModel()

    def no_thread(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", no_thread)
    assert model.start(listing, out, SIDE, 1) is False
    assert model.last_error and "描画を開始できません" in model.last_error
    assert model.running() is False
    assert model.status(out)["state"] == "error"
    assert not (out / build.LOCK_FILE).exists()


def test_model_start_failure_reports_reason_instead_of_running(tmp_path):
    model = TeacherBuildModel()
    assert model.start(tmp_path / "missing.txt", tmp_path / "out", SIDE, 1) is False
    assert model.last_error and "一覧を読めません" in model.last_error
    assert model.running() is False
