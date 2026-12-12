"""教師描画画面の操作（開始・停止・状態）と、CLIからの呼び出しを確かめる。画面は作らない。"""

from __future__ import annotations

import time
from pathlib import Path

from PIL import Image

from image_drawer.dataset.cli import main as dataset_main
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
