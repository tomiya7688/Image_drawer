"""教師データ生成の協調中断（共通キュー）と途中再開を確かめる。

確かめること:
- 中断要求が出たら、画像の境界で保存を終えてから終了コード75で止まる。
- 再開（SHARED_QUEUE_RESUME=1）で保存済みの画像を描き直さず、続きから進む。
- 中断→再開の結果が、一回で完了した場合と同じ保存内容になる（時間を除く）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

import scripts.build_teacher_dataset as build

SIDE = 32


def _make_images(folder: Path, count: int) -> Path:
    # テスト用の小さなPNGを作り、画像パスの一覧ファイルを返す。
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for index in range(count):
        path = folder / f"img{index}.png"
        color = (index * 60 % 256, 100, 200 - index * 30)
        Image.new("RGB", (48, 40), color).save(path)
        lines.append(str(path))
    listing = folder / "list.txt"
    listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return listing


def _records(out: Path) -> dict[str, dict]:
    # 保存済みの教師の記録を、時間を除いて保存名ごとに読む。
    result = {}
    for path in sorted(out.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        record.pop("seconds", None)
        result[path.name] = record
    return result


def _preempt_after(monkeypatch: pytest.MonkeyPatch, allowed_checks: int) -> None:
    # 境界の確認を allowed_checks 回まで「要求なし」にし、その後は「要求あり」にする。
    calls = {"n": 0}

    def fake() -> bool:
        calls["n"] += 1
        return calls["n"] > allowed_checks

    monkeypatch.setattr(build, "_preempt_requested", fake)


def _count_paints(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    # 実際に描いた回数を数える（保存済みの読み飛ばしを確かめるため）。
    counter = [0]
    original = build.TeacherPainter

    class Counting(original):  # type: ignore[misc, valid-type]
        def paint(self, image):  # type: ignore[no-untyped-def]
            counter[0] += 1
            return super().paint(image)

    monkeypatch.setattr(build, "TeacherPainter", Counting)
    return counter


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # 実際のキューの環境変数が試験に混ざらないようにする。
    monkeypatch.delenv("SHARED_QUEUE_PREEMPT_FILE", raising=False)
    monkeypatch.delenv("SHARED_QUEUE_RESUME", raising=False)


# {
#   責務: [ test_preempt_saves_finished_images_and_exits_75: 中断要求で保存済みの分だけ残して75で終わることを確かめる ]
#   処理: [ 1: 3枚の一覧を作る 2: 1枚目の後に要求を出す 3: 終了コード75と保存数1を確かめる ]
#   引数: [ tmp_path: 一時の作業フォルダ, monkeypatch: 要求の差し替え ]
#   戻り値: [ なし ]
# }
def test_preempt_saves_finished_images_and_exits_75(tmp_path: Path, monkeypatch) -> None:
    listing = _make_images(tmp_path / "in", 3)
    out = tmp_path / "out"
    _preempt_after(monkeypatch, allowed_checks=1)

    with pytest.raises(SystemExit) as caught:
        build.main(["--list", str(listing), "--side", str(SIDE), "--out", str(out)])

    assert caught.value.code == 75
    assert len(list(out.glob("*.json"))) == 1
    # 途中の一時ファイルを残さない（保存は置換で行う）
    assert not list(out.glob("*.tmp"))


# {
#   責務: [ test_resume_after_preempt_equals_single_run: 中断→再開の保存内容が一回完了と同じになることを確かめる ]
#   処理: [ 1: 一回で完了した結果を作る 2: 同じ画像で中断し再開する 3: 保存内容を比べる ]
#   引数: [ tmp_path: 一時の作業フォルダ, monkeypatch: 要求と再開の環境 ]
#   戻り値: [ なし ]
# }
def test_resume_after_preempt_equals_single_run(tmp_path: Path, monkeypatch) -> None:
    listing = _make_images(tmp_path / "in", 3)
    single = tmp_path / "single"
    assert build.main(["--list", str(listing), "--side", str(SIDE), "--out", str(single)]) == 0

    split = tmp_path / "split"
    _preempt_after(monkeypatch, allowed_checks=1)
    with pytest.raises(SystemExit) as caught:
        build.main(["--list", str(listing), "--side", str(SIDE), "--out", str(split)])
    assert caught.value.code == 75

    # 再開: 要求を外し、再開の印を付けて同じコマンドを再実行する
    monkeypatch.setattr(build, "_preempt_requested", lambda: False)
    monkeypatch.setenv("SHARED_QUEUE_RESUME", "1")
    assert build.main(["--list", str(listing), "--side", str(SIDE), "--out", str(split)]) == 0

    assert len(_records(split)) == 3
    assert _records(split) == _records(single)


# {
#   責務: [ test_resume_does_not_repaint_saved_images: 再開時に保存済みの1枚目を描き直さないことを確かめる ]
#   処理: [ 1: 1枚目だけ保存して中断する 2: 再開で描いた回数を数える 3: 残り2枚だけ描かれたことを確かめる ]
#   引数: [ tmp_path: 一時の作業フォルダ, monkeypatch: 要求・描画回数の差し替え ]
#   戻り値: [ なし ]
# }
def test_resume_does_not_repaint_saved_images(tmp_path: Path, monkeypatch) -> None:
    listing = _make_images(tmp_path / "in", 3)
    out = tmp_path / "out"
    _preempt_after(monkeypatch, allowed_checks=1)
    with pytest.raises(SystemExit):
        build.main(["--list", str(listing), "--side", str(SIDE), "--out", str(out)])

    paints = _count_paints(monkeypatch)
    monkeypatch.setattr(build, "_preempt_requested", lambda: False)
    monkeypatch.setenv("SHARED_QUEUE_RESUME", "1")
    assert build.main(["--list", str(listing), "--side", str(SIDE), "--out", str(out)]) == 0

    assert paints[0] == 2


# {
#   責務: [ test_environment_request_file_triggers_preempt: キューが渡す要求ファイルで実際に75になることを確かめる ]
#   処理: [ 1: 要求ファイルを作って環境変数で渡す 2: 終了コード75を確かめる ]
#   引数: [ tmp_path: 一時の作業フォルダ, monkeypatch: 環境変数の設定 ]
#   戻り値: [ なし ]
# }
def test_environment_request_file_triggers_preempt(tmp_path: Path, monkeypatch) -> None:
    listing = _make_images(tmp_path / "in", 2)
    request = tmp_path / "preempt.req"
    request.write_text("1", encoding="utf-8")
    monkeypatch.setenv("SHARED_QUEUE_PREEMPT_FILE", str(request))

    with pytest.raises(SystemExit) as caught:
        build.main(["--list", str(listing), "--side", str(SIDE), "--out", str(tmp_path / "out")])
    assert caught.value.code == 75
