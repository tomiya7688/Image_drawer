import json
from types import SimpleNamespace

import pytest

from image_drawer.gui import main


def test_gui_headless_check(capsys):
    assert main(["--check"]) == 0

    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"component": "gui", "status": "ok"}
    assert captured.err == ""


# {
#   責務: [ test_run_starts_auto_cleanup: 起動処理が保存先を片付け、失敗しても起動が続くことを確かめる ]
#   処理: [ 1: 画面を偽物に差し替える 2: run を呼ぶ 3: 片付けの呼び出しと終了コードを確かめる ]
#   引数: [ monkeypatch: 差し替え, tmp_path: 保存先, fails: 片付けが例外を出すか ]
#   戻り値: [ なし ]
# }
@pytest.mark.parametrize("fails", [False, True])
def test_run_starts_auto_cleanup(monkeypatch, tmp_path, fails):
    app = pytest.importorskip("image_drawer.gui.app")
    calls = []
    threads = []
    start = app._start_auto_cleanup

    def cleanup(root):
        calls.append(root)
        if fails:
            raise OSError("boom")
        return {"deleted": [], "skipped": 0, "errors": 0}

    monkeypatch.setattr(app.tk, "Tk", lambda: SimpleNamespace(mainloop=lambda: None))
    monkeypatch.setattr(app, "build_main_window", lambda root: None)
    monkeypatch.setattr(app, "auto_cleanup", cleanup)
    # 実際の設定ファイルを読まないよう、存在しない場所へ向ける
    monkeypatch.setattr(app.gui_settings, "SETTINGS_PATH", tmp_path / "none.json")
    monkeypatch.setattr(app, "_start_auto_cleanup", lambda out: threads.append(start(out)))

    # 教師描画が作った保存先だと分かる目印を置く（目印が無い保存先は片付けない）
    (tmp_path / "state.json").write_text(
        '{"output_kind": "teacher_build", "run_id": "old"}', encoding="utf-8"
    )
    assert app.run(teacher_out=tmp_path) == 0
    threads[0].join(timeout=5)
    assert calls == [tmp_path]

    # 保存先が未指定なら片付けない
    assert app.run() == 0
    assert threads[1] is None
    assert calls == [tmp_path]
