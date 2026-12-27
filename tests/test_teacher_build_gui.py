"""教師描画画面の操作（開始・停止・状態）と、CLIからの呼び出しを確かめる。画面は作らない。"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest
from PIL import Image

from image_drawer.dataset.cli import main as dataset_main  # image-drawer-dataset の入口
from image_drawer.gui import teacher_build
from image_drawer.gui.teacher_build import TeacherBuildModel
from image_drawer.storage.report import TEACHER_OUTPUT_KIND
from image_drawer.storage import report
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


# {
#   責務: [ _record_cleanup: 片付けを偽物に差し替え、呼ばれた保存先を集める ]
#   処理: [ 1: report.auto_cleanup を差し替える ]
#   引数: [ monkeypatch: 差し替え, fails: 偽物が例外を出すか ]
#   戻り値: [ calls: 呼ばれた保存先の一覧 ]
# }
# {
#   責務: [ _mark_output: 教師描画が作った保存先だと分かる目印（前の実行の state.json）を置く ]
#   処理: [ 1: 保存先を作る 2: 識別子を持つ state.json を書く ]
#   引数: [ out: 保存先 ]
#   戻り値: [ なし ]
# }
def _mark_output(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    marker = {"output_kind": TEACHER_OUTPUT_KIND, "state": "completed", "run_id": "old"}
    (out / "state.json").write_text(json.dumps(marker), encoding="utf-8")


def _record_cleanup(monkeypatch, fails: bool = False) -> list:
    calls: list = []

    # {
    #   責務: [ fake: 保存先を記録し、指定があれば例外を出す ]
    #   処理: [ 1: 記録する 2: fails なら OSError ]
    #   引数: [ root: 片付け先, exclude: 片付けから外すパス（記録しない） ]
    #   戻り値: [ result: 失敗の無い片付け結果 ]
    # }
    def fake(root, exclude=()):
        calls.append(root)
        if fails:
            raise OSError("boom")
        return {"deleted": [], "skipped": 0, "errors": 0}

    monkeypatch.setattr(report, "auto_cleanup", fake)
    return calls


# {
#   責務: [ test_model_start_cleans_output_once: 開始できた時は保存先を1回片付け、片付けの例外でも描画が完了することを確かめる ]
#   処理: [ 1: 片付けを偽物にする 2: 開始して完了を待つ 3: 呼び出し回数と結果を確かめる ]
#   引数: [ tmp_path: 作業場所, monkeypatch: 差し替え, fails: 片付けが例外を出すか ]
#   戻り値: [ なし ]
# }
@pytest.mark.parametrize("fails", [False, True])
def test_model_start_cleans_output_once(tmp_path, monkeypatch, fails):
    listing = _listing(tmp_path, 1)
    out = tmp_path / "out"
    _mark_output(out)
    calls = _record_cleanup(monkeypatch, fails)
    model = TeacherBuildModel()
    assert model.start(listing, out, SIDE, 1) is True
    assert _wait_finished(model) == {"event": "finished", "code": build.EXIT_COMPLETED}
    assert calls == [out]


# {
#   責務: [ test_model_start_does_not_clean_unmarked_output: 目印の無い保存先（教師描画が作っていないフォルダ）は、開始しても古い.tmpに触れないことを確かめる ]
#   処理: [ 1: 目印の無い保存先に古い.tmpを置く 2: 開始して完了を待つ 3: .tmpが残り、開始の記録に目印の識別子が入ることを確かめる ]
#   引数: [ tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_model_start_does_not_clean_unmarked_output(tmp_path):
    listing = _listing(tmp_path, 1)
    out = tmp_path / "out"
    out.mkdir()
    other = out / "other.tmp"
    other.write_bytes(b"partial")
    os.utime(other, (0, 0))
    model = TeacherBuildModel()
    assert model.start(listing, out, SIDE, 1) is True
    assert _wait_finished(model) == {"event": "finished", "code": build.EXIT_COMPLETED}
    assert other.exists()
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["output_kind"] == TEACHER_OUTPUT_KIND


# {
#   責務: [ test_model_start_skips_cleanup_for_broad_output: 広すぎる保存先では片付けず、描画は完了することを確かめる ]
#   処理: [ 1: プロジェクトのルートを保存先の下に差し替える 2: 開始して完了を待つ 3: 片付けが呼ばれないこととログを確かめる ]
#   引数: [ tmp_path: 作業場所, monkeypatch: 差し替え, caplog: ログ ]
#   戻り値: [ なし ]
# }
def test_model_start_skips_cleanup_for_broad_output(tmp_path, monkeypatch, caplog):
    listing = _listing(tmp_path, 1)
    out = tmp_path / "out"
    calls = _record_cleanup(monkeypatch)
    # 保存先がプロジェクトの上位フォルダと判定される状態を作る（実リポジトリには書かない）
    monkeypatch.setattr(teacher_build, "PROJECT_ROOT", out / "child")
    model = TeacherBuildModel()
    assert model.start(listing, out, SIDE, 1) is True
    assert _wait_finished(model) == {"event": "finished", "code": build.EXIT_COMPLETED}
    assert calls == []
    assert caplog.text.count("範囲が広すぎる") == 1
    assert str(out) not in caplog.text


# {
#   責務: [ test_model_rejected_start_does_not_clean: 開始できない時は片付けないことを確かめる ]
#   処理: [ 1: 保存先を作る 2: 存在しない一覧で開始する 3: 片付けが呼ばれないことを確かめる ]
#   引数: [ tmp_path: 作業場所, monkeypatch: 差し替え ]
#   戻り値: [ なし ]
# }
def test_model_rejected_start_does_not_clean(tmp_path, monkeypatch):
    calls = _record_cleanup(monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    assert TeacherBuildModel().start(tmp_path / "missing.txt", out, SIDE, 1) is False
    assert calls == []


# {
#   責務: [ test_model_start_keeps_list_file_in_output: 保存先に置いた古い一覧ファイルが開始時の片付けで消えないことを確かめる ]
#   処理: [ 1: 保存先に一覧を list.tmp として置き更新時刻を古くする 2: 開始して完了を待つ 3: 一覧が残り、他の古い.tmpが消えたことを確かめる ]
#   引数: [ tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_model_start_keeps_list_file_in_output(tmp_path):
    out = tmp_path / "out"
    _mark_output(out)
    listing = out / "list.tmp"
    listing.write_bytes(_listing(tmp_path, 1).read_bytes())
    other = out / "other.tmp"
    other.write_bytes(b"partial")
    for path in (listing, other):
        os.utime(path, (0, 0))
    model = TeacherBuildModel()
    assert model.start(listing, out, SIDE, 1) is True
    assert _wait_finished(model) == {"event": "finished", "code": build.EXIT_COMPLETED}
    assert listing.exists()
    assert not other.exists()
