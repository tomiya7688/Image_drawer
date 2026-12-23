from pathlib import Path
from types import SimpleNamespace

import pytest

from image_drawer.gui import settings
from image_drawer.storage.report import is_too_broad_root


# {
#   責務: [ launch: 画面を偽物にして run を呼び、片付けを呼んだ保存先を集める ]
#   処理: [ 1: 画面と片付けを差し替える 2: run を呼ぶ 3: 片付けのスレッドを待つ ]
#   引数: [ monkeypatch: 差し替え, settings_path: 使う設定ファイル ]
#   戻り値: [ calls: 片付けに渡った保存先の一覧 ]
# }
def launch(monkeypatch, settings_path):
    app = pytest.importorskip("image_drawer.gui.app")
    calls = []
    threads = []
    start = app._start_auto_cleanup

    def cleanup(root):
        calls.append(root)
        return {"deleted": [], "skipped": 0, "errors": 0}

    monkeypatch.setattr(settings, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(app.tk, "Tk", lambda: SimpleNamespace(mainloop=lambda: None))
    monkeypatch.setattr(app, "build_main_window", lambda root: None)
    monkeypatch.setattr(app, "auto_cleanup", cleanup)
    monkeypatch.setattr(app, "_start_auto_cleanup", lambda out: threads.append(start(out)))

    assert app.run() == 0
    if threads[0] is not None:
        threads[0].join(timeout=5)
    return calls


# {
#   責務: [ test_started_build_folder_is_cleaned_on_next_launch: 開始した保存先が次の起動で片付けに渡ることを確かめる ]
#   処理: [ 1: 相対パスの保存先で描画を開始する 2: 作業フォルダを変えて起動する 3: 絶対パスで渡ることを確かめる ]
#   引数: [ monkeypatch: 差し替え, tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_started_build_folder_is_cleaned_on_next_launch(monkeypatch, tmp_path):
    teacher_build = pytest.importorskip("image_drawer.gui.teacher_build")
    monkeypatch.setattr(teacher_build.build, "_read_list", lambda path: [])
    monkeypatch.setattr(teacher_build.build, "begin_run", lambda *a: SimpleNamespace(run_id="r"))
    monkeypatch.setattr(teacher_build.build, "finish_run", lambda *a: 0)
    settings_path = tmp_path / "data" / "gui_settings.json"
    (tmp_path / "out").mkdir()
    monkeypatch.chdir(tmp_path)
    model = teacher_build.TeacherBuildModel(
        remember=lambda out: settings.save_teacher_out(settings_path, out)
    )
    assert model.start(tmp_path / "list.txt", teacher_build.Path("out"), 128, 1)
    model.thread.join(timeout=5)

    monkeypatch.chdir(tmp_path / "data")
    assert launch(monkeypatch, settings_path) == [(tmp_path / "out").resolve()]


# {
#   責務: [ test_rejected_start_is_not_remembered: 開始できなかった保存先は覚えないことを確かめる ]
#   引数: [ tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_rejected_start_is_not_remembered(tmp_path):
    teacher_build = pytest.importorskip("image_drawer.gui.teacher_build")
    remembered = []
    model = teacher_build.TeacherBuildModel(remember=remembered.append)

    assert not model.start(tmp_path / "missing.txt", tmp_path / "out", 128, 1)
    assert remembered == []


# {
#   責務: [ test_unusable_settings_do_not_stop_launch: 使えない設定や無い保存先では片付けずに起動することを確かめる ]
#   引数: [ monkeypatch: 差し替え, tmp_path: 作業場所, content: 設定ファイルの中身 ]
#   戻り値: [ なし ]
# }
@pytest.mark.parametrize(
    "content",
    [
        None,
        b"{broken",
        b"\xff\xfe",
        b"[]",
        b'{"teacher_out": 1}',
        b'{"teacher_out": ""}',
        b'{"teacher_out": "relative"}',
    ],
)
def test_unusable_settings_do_not_stop_launch(monkeypatch, tmp_path, content):
    settings_path = tmp_path / "gui_settings.json"
    if content is not None:
        settings_path.write_bytes(content)

    assert launch(monkeypatch, settings_path) == []


# {
#   責務: [ test_missing_folder_is_not_cleaned: 覚えた保存先が無くなっていれば片付けを呼ばないことを確かめる ]
#   引数: [ monkeypatch: 差し替え, tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_missing_folder_is_not_cleaned(monkeypatch, tmp_path):
    settings_path = tmp_path / "gui_settings.json"
    settings.save_teacher_out(settings_path, tmp_path / "gone")

    assert settings.load_teacher_out(settings_path) == (tmp_path / "gone").resolve()
    assert launch(monkeypatch, settings_path) == []


# {
#   責務: [ test_save_failure_is_not_raised: 設定を書けなくても例外を出さないことを確かめる ]
#   引数: [ tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_save_failure_is_not_raised(tmp_path):
    (tmp_path / "file").write_text("x", encoding="utf-8")

    settings.save_teacher_out(tmp_path / "file" / "gui_settings.json", tmp_path)


# {
#   責務: [ test_too_broad_root: ルート・リポジトリ・その上位は広すぎ、中の保存先は対象にすることを確かめる ]
#   引数: [ tmp_path: 作業場所 ]
#   戻り値: [ なし ]
# }
def test_too_broad_root(tmp_path):
    project = tmp_path / "parent" / "repo"
    normal = project / "data" / "teacher"
    normal.mkdir(parents=True)

    assert is_too_broad_root(Path(tmp_path.anchor), project)
    assert is_too_broad_root(project, project)
    assert is_too_broad_root(project.parent, project)
    assert not is_too_broad_root(normal, project)


# {
#   責務: [ test_broad_folder_is_not_cleaned: 広すぎる保存先では起動しても片付けず、ログにパスを書かないことを確かめる ]
#   引数: [ monkeypatch: 差し替え, tmp_path: 作業場所, caplog: ログ ]
#   戻り値: [ なし ]
# }
def test_broad_folder_is_not_cleaned(monkeypatch, tmp_path, caplog):
    app = pytest.importorskip("image_drawer.gui.app")
    settings_path = tmp_path / "gui_settings.json"
    settings.save_teacher_out(settings_path, app.PROJECT_ROOT)

    assert launch(monkeypatch, settings_path) == []
    assert len(caplog.records) == 1
    assert str(app.PROJECT_ROOT) not in caplog.text
