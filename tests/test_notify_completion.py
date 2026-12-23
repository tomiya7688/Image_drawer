"""完了通知（F23）のテスト。winsound と通知関数はmonkeypatchし、実際の音は鳴らさない。"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
from inference_helpers import SIDE, scripted_registry

from image_drawer.gui import controller as controller_module
from image_drawer.gui import notify
from image_drawer.gui.controller import GenerationComplete, GenerationController, GenerationFailed
from image_drawer.inference.session import DrawRequest


def request_for() -> DrawRequest:
    return DrawRequest("猫", "scripted", width=SIDE, height=SIDE)


def run_to_completion(tmp_path: Path, controller: GenerationController):
    # 生成を開始して完了まで待ち、poll() の結果を返す
    assert controller.start(request_for(), tmp_path / "g")
    controller.wait(10)
    return controller.poll()


# {
#   責務: [ test_completion_notifies_once: 完了へ移った時に通知を1回だけ呼ぶことを確かめる ]
#   引数: [ tmp_path: 一時ディレクトリ, monkeypatch: 差し替え用 ]
#   戻り値: [ ]
# }
def test_completion_notifies_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(controller_module, "notify_completion", lambda count: calls.append(count))
    controller = GenerationController(scripted_registry())
    state = run_to_completion(tmp_path, controller)
    assert isinstance(state, GenerationComplete)
    assert len(calls) == 1 and calls[0] >= 0
    controller.poll()  # 取り込み済みの後の poll は通知しない
    assert len(calls) == 1


# {
#   責務: [ test_notify_failure_keeps_result: 通知が例外でも完了結果が変わらないことを確かめる ]
#   引数: [ tmp_path: 一時ディレクトリ, monkeypatch: 差し替え用 ]
#   戻り値: [ ]
# }
def test_notify_failure_keeps_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(count: int) -> bool:
        raise RuntimeError("音が鳴らせない")

    monkeypatch.setattr(controller_module, "notify_completion", broken)
    controller = GenerationController(scripted_registry())
    state = run_to_completion(tmp_path, controller)
    assert isinstance(state, GenerationComplete) and state.episode_path.is_file()


# {
#   責務: [ test_failed_generation_does_not_notify: 失敗では完了通知を呼ばないことを確かめる ]
#   引数: [ tmp_path: 一時ディレクトリ, monkeypatch: 差し替え用 ]
#   戻り値: [ ]
# }
def test_failed_generation_does_not_notify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(controller_module, "notify_completion", lambda count: calls.append(count))

    def failing(request, policies, *, cancel=None, on_progress=None):
        raise ValueError("テスト用の失敗")

    controller = GenerationController(scripted_registry(), service=failing)
    state = run_to_completion(tmp_path, controller)
    assert isinstance(state, GenerationFailed)
    assert calls == []


# {
#   責務: [ fake_winsound: winsound が無い環境でも通知テストを動かすため、音を鳴らさない偽の winsound を差し込む ]
#   処理: [
#     1: types.ModuleType("winsound") を作り、MB_OK と MessageBeep（既定は何もしない）を持たせる
#     2: monkeypatch.setitem で sys.modules に登録し、テスト後に元へ戻す
#   ]
#   引数: [ monkeypatch: 差し替え用 ]
#   戻り値: [ winsound: 差し込んだ偽モジュール ]
#   副作用: [ sys.modules を一時的に書き換える（テスト後に戻る） ]
# }
def fake_winsound(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    winsound = types.ModuleType("winsound")
    winsound.MB_OK = 0
    winsound.MessageBeep = lambda kind: None
    monkeypatch.setitem(sys.modules, "winsound", winsound)
    return winsound


# {
#   責務: [ test_notify_completion_plays_beep_once: winsoundの完了音が1回だけ鳴ることを確かめる ]
#   引数: [ monkeypatch: 差し替え用 ]
#   戻り値: [ ]
# }
def test_notify_completion_plays_beep_once(monkeypatch: pytest.MonkeyPatch) -> None:
    winsound = fake_winsound(monkeypatch)
    beeps: list[int] = []
    monkeypatch.setattr(notify.sys, "platform", "win32")
    monkeypatch.setattr(winsound, "MessageBeep", lambda kind: beeps.append(kind))
    assert notify.notify_completion(3) is True
    assert len(beeps) == 1


# {
#   責務: [ test_notify_completion_respects_setting_and_errors: 設定オフでは鳴らさず、例外は偽として返すことを確かめる ]
#   引数: [ monkeypatch: 差し替え用 ]
#   戻り値: [ ]
# }
def test_notify_completion_respects_setting_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    winsound = fake_winsound(monkeypatch)
    beeps: list[int] = []
    monkeypatch.setattr(notify.sys, "platform", "win32")
    monkeypatch.setattr(winsound, "MessageBeep", lambda kind: beeps.append(kind))
    assert notify.notify_completion(1, sound_enabled=False) is False
    assert beeps == []

    def raising(kind):
        raise OSError("音声デバイスなし")

    monkeypatch.setattr(winsound, "MessageBeep", raising)
    assert notify.notify_completion(1) is False


def test_completion_text_is_japanese() -> None:
    assert notify.completion_text(4) == "完了しました（4件）"
