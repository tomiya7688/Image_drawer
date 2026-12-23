"""保存容量パネルのテスト。純粋関数はTkを使わず、画面の構築だけ表示環境が無ければ飛ばす。"""

import os
import tkinter as tk
from pathlib import Path

import pytest

from image_drawer.gui.storage_panel import (
    INCOMPLETE_STATUS,
    LABEL_FAILED,
    LABEL_MODELS,
    LABEL_PROGRESS,
    LABEL_WORKS,
    STORAGE_LABELS,
    StoragePanel,
    build_rows,
    collect_usage,
    collect_usage_report,
    status_text,
    teacher_dir_from_text,
    total_bytes,
    total_text,
)

GB = 1024**3
MB = 1024**2


# {
#   責務: [ test_labels_are_plain_japanese_in_design_order: 4行の表示名が設計書の言葉と順番どおりか確かめる ]
#   処理: [ 1: STORAGE_LABELS を比べる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_labels_are_plain_japanese_in_design_order():
    assert STORAGE_LABELS == (
        "作品と画像",
        "モデル",
        "教師データの途中経過",
        "失敗した作業の記録",
    )


# {
#   責務: [ test_rows_never_show_internal_file_names: 行の文字にファイル名や内部用語が出ないことを確かめる ]
#   処理: [ 1: 既定と未設定の両方で行を作る 2: 禁止語が含まれないか調べる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_rows_never_show_internal_file_names():
    usage = {LABEL_WORKS: GB, LABEL_MODELS: MB, LABEL_PROGRESS: 5 * MB, LABEL_FAILED: 10}
    banned = ("run.lock", "failed.jsonl", ".tmp", "PID", "pid")
    for teacher_set in (True, False):
        for row in build_rows(usage, teacher_set=teacher_set):
            text = " ".join((row.label, row.size_text, row.note))
            assert not any(word in text for word in banned)


# {
#   責務: [ test_build_rows_formats_sizes_per_label: 行ごとの容量の表示を確かめる ]
#   処理: [ 1: 既知の容量で行を作る 2: 各行の容量の文字と順番を比べる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_build_rows_formats_sizes_per_label():
    usage = {LABEL_WORKS: int(13.5 * GB), LABEL_MODELS: 0, LABEL_PROGRESS: 2 * MB}
    rows = build_rows(usage)
    assert [row.label for row in rows] == list(STORAGE_LABELS)
    assert rows[0].size_text == "13.5 GB"
    assert rows[1].size_text == "0 B"
    assert rows[2].size_text == "2.0 MB"
    assert rows[3].size_text == "0 B"


# {
#   責務: [ test_unset_teacher_dir_adds_note: 教師データの保存先が未設定の時だけ注記が出ることを確かめる ]
#   処理: [ 1: teacher_set=False で途中経過の注記を見る 2: teacher_set=True では既定の注記のままか見る ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_unset_teacher_dir_adds_note():
    unset = {row.label: row.note for row in build_rows({}, teacher_set=False)}
    set_ = {row.label: row.note for row in build_rows({}, teacher_set=True)}
    assert "未設定" in unset[LABEL_PROGRESS]
    assert "未設定" not in set_[LABEL_PROGRESS]


# {
#   責務: [ test_total_is_sum_of_known_rows: 合計が4行の和になり、未知の表示名を数えないことを確かめる ]
#   処理: [ 1: 既知の行と未知の行を含む辞書で合計を出す 2: 合計バイトと表示を比べる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_total_is_sum_of_known_rows():
    usage = {LABEL_WORKS: int(13.0 * GB), LABEL_MODELS: int(0.5 * GB), "その他": 99 * GB}
    assert total_bytes(usage) == int(13.5 * GB)
    assert total_text(usage) == "合計 13.5 GB"


# {
#   責務: [ test_total_of_empty_usage_is_zero: 何も無い時の合計が0になることを確かめる ]
#   処理: [ 1: 空の辞書で合計を出す ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_total_of_empty_usage_is_zero():
    assert total_bytes({}) == 0
    assert total_text({}) == "合計 0 B"


# {
#   責務: [ test_collect_usage_splits_folders_without_double_count: フォルダ別の集計と失敗の記録の切り分けを確かめる ]
#   処理: [ 1: 一時フォルダに各種ファイルを作る 2: collect_usage の値を確かめる 3: 合計が重複しないことを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_collect_usage_splits_folders_without_double_count(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.png").write_bytes(b"x" * 100)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.bin").write_bytes(b"y" * 200)
    teacher = tmp_path / "teacher_out"
    teacher.mkdir()
    (teacher / "abc.json").write_bytes(b"z" * 300)
    (teacher / "failed.jsonl").write_bytes(b"f" * 40)
    usage = collect_usage(tmp_path, teacher)
    assert usage[LABEL_WORKS] == 100
    assert usage[LABEL_MODELS] == 200
    assert usage[LABEL_PROGRESS] == 300
    assert usage[LABEL_FAILED] == 40
    assert total_bytes(usage) == 640


# {
#   責務: [ test_collect_usage_without_teacher_dir_counts_zero: 保存先が未設定なら途中経過と失敗が0になることを確かめる ]
#   処理: [ 1: 保存先をNoneにして集計する 2: 2つの行が0か確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_collect_usage_without_teacher_dir_counts_zero(tmp_path):
    usage = collect_usage(tmp_path, None)
    assert usage[LABEL_PROGRESS] == 0
    assert usage[LABEL_FAILED] == 0


# {
#   責務: [ test_panel_constructs_when_display_available: 画面の部品が作れ、更新でエラーにならないことを確かめる ]
#   処理: [ 1: 表示環境が無ければ飛ばす 2: パネルを作り refresh を呼ぶ 3: 行数を確かめて破棄する ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_panel_constructs_when_display_available(tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("表示環境が無いため画面の構築を飛ばします")
    try:
        panel = StoragePanel(root, project_root=tmp_path, teacher_out=None)
        panel.refresh()
        assert set(panel.labels) == set(STORAGE_LABELS)
        assert panel.total.cget("text") == "合計 0 B"
    finally:
        root.destroy()


# {
#   責務: [ test_teacher_dir_from_text_treats_blank_as_unset: 空の入力は未設定、空白を除いたパスは保存先になることを確かめる ]
#   処理: [ 1: 空と空白だけの入力でNoneになるか見る 2: 前後に空白がある入力が除いた保存先になるか見る ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_teacher_dir_from_text_treats_blank_as_unset():
    assert teacher_dir_from_text("") is None
    assert teacher_dir_from_text("   ") is None
    assert teacher_dir_from_text("  some/dir  ") == Path("some/dir")


# {
#   責務: [ test_panel_relative_teacher_dir_resolves_from_project_root: 相対パスの保存先がcwdではなくproject_root基準で数えられることを確かめる ]
#   処理: [ 1: project_root配下に教師データを置き、cwdを別フォルダへ移す 2: 相対パスを入力して更新する 3: teacher_dirがproject_root結合のパスか見る 4: 途中経過の行が300 Bになることを見る ]
#   引数: [ tmp_path: 一時フォルダ, monkeypatch: cwdを一時的に変える ]
#   戻り値: [ なし ]
# }
def test_panel_relative_teacher_dir_resolves_from_project_root(tmp_path, monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("表示環境が無いため画面の構築を飛ばします")
    try:
        (tmp_path / "rel_out").mkdir()
        (tmp_path / "rel_out" / "abc.json").write_bytes(b"z" * 300)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        panel = StoragePanel(root, project_root=tmp_path)
        panel.teacher_var.set("  rel_out  ")
        assert panel.teacher_dir() == tmp_path / "rel_out"
        panel.refresh()
        assert panel.labels[LABEL_PROGRESS][0].cget("text") == "300 B"
    finally:
        root.destroy()


# {
#   責務: [ test_panel_teacher_dir_reflects_in_progress_row: 入力欄の保存先の使用量が途中経過の行に出ることを確かめる ]
#   処理: [ 1: 一時フォルダに教師データを置く 2: 入力欄へそのパスを入れて更新する 3: 途中経過の行と合計を確かめる 4: 入力欄を空にすると0 Bへ戻ることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_panel_teacher_dir_reflects_in_progress_row(tmp_path):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("表示環境が無いため画面の構築を飛ばします")
    try:
        teacher = tmp_path / "teacher_out"
        teacher.mkdir()
        (teacher / "abc.json").write_bytes(b"z" * 300)
        panel = StoragePanel(root, project_root=tmp_path)
        panel.teacher_var.set(str(teacher))
        panel.refresh()
        assert panel.labels[LABEL_PROGRESS][0].cget("text") == "300 B"
        assert "未設定" not in panel.labels[LABEL_PROGRESS][1].cget("text")
        panel.teacher_var.set("")
        panel.refresh()
        assert panel.labels[LABEL_PROGRESS][0].cget("text") == "0 B"
        assert "未設定" in panel.labels[LABEL_PROGRESS][1].cget("text")
    finally:
        root.destroy()


# {
#   責務: [ test_teacher_dir_inside_works_is_not_double_counted: 保存先が作品フォルダの中にあっても同じファイルを二重に数えないことを確かめる ]
#   処理: [ 1: data の中に途中経過フォルダと画像を置く 2: 保存先を途中経過フォルダにして集計する 3: 作品・途中経過・失敗の内訳と合計を確かめる 4: 保存先を data 自体にしても合計が変わらないことを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_teacher_dir_inside_works_is_not_double_counted(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.png").write_bytes(b"x" * 100)
    progress = data / "progress"
    progress.mkdir()
    (progress / "abc.json").write_bytes(b"z" * 300)
    (progress / "failed.jsonl").write_bytes(b"f" * 40)

    report = collect_usage_report(tmp_path, progress)
    assert report.usage[LABEL_WORKS] == 100
    assert report.usage[LABEL_PROGRESS] == 300
    assert report.usage[LABEL_FAILED] == 40
    assert total_bytes(report.usage) == 440

    # 保存先が data 自体（同じフォルダ）の時は、中身を作品として1回だけ数える
    report_same = collect_usage_report(tmp_path, data)
    assert total_bytes(report_same.usage) == 440
    assert report_same.usage[LABEL_WORKS] == 440
    assert report_same.usage[LABEL_PROGRESS] == 0


# {
#   責務: [ test_teacher_dir_outside_works_keeps_breakdown: 保存先が作品フォルダを含む外側にあっても、作品・モデルの内訳が保たれることを確かめる ]
#   処理: [ 1: data と models と保存先の直下に別のファイルを置く 2: 保存先をプロジェクト直下にして集計する 3: 作品・モデル・途中経過の内訳を確かめる 4: 合計が重複しないことを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_teacher_dir_outside_works_keeps_breakdown(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.png").write_bytes(b"x" * 100)
    models = tmp_path / "models"
    models.mkdir()
    (models / "m.bin").write_bytes(b"y" * 200)
    (tmp_path / "other.txt").write_bytes(b"o" * 50)

    report = collect_usage_report(tmp_path, tmp_path)
    assert report.usage[LABEL_WORKS] == 100
    assert report.usage[LABEL_MODELS] == 200
    assert report.usage[LABEL_PROGRESS] == 50
    assert report.usage[LABEL_FAILED] == 0
    assert total_bytes(report.usage) == 350


# {
#   責務: [ test_unreadable_folder_marks_status_incomplete: 読めないフォルダがあると不完全として記録されることを確かめる ]
#   処理: [ 1: data の列挙が失敗する os.walk を差し替える 2: 集計して incomplete を見る 3: 状態行の文字に不完全の注記が出ることと、絶対パスが出ないことを見る ]
#   引数: [ tmp_path: 一時フォルダ, monkeypatch: os.walk を一時的に差し替える ]
#   戻り値: [ なし ]
# }
def test_unreadable_folder_marks_status_incomplete(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "a.png").write_bytes(b"x" * 100)
    real_walk = os.walk

    # Windows では chmod で読取り拒否を再現できないため、列挙の失敗を発火させる
    def fake_walk(top, *args, onerror=None, **kwargs):
        if Path(top) == data:
            onerror(PermissionError(13, "Permission denied", str(data / "locked")))
            return iter(())
        return real_walk(top, *args, onerror=onerror, **kwargs)

    monkeypatch.setattr(os, "walk", fake_walk)
    report = collect_usage_report(tmp_path, None)
    assert report.incomplete is True
    text = status_text(report)
    assert INCOMPLETE_STATUS in text
    assert str(tmp_path) not in text
    assert "容量を数えました" not in text


# {
#   責務: [ test_status_text_reports_missing_and_complete: 保存先の有無と読取りの状態から状態行を作れることを確かめる ]
#   処理: [ 1: 正常な保存先ありの報告で通常の注記を見る 2: 保存先が無い報告で0 B の注記を見る ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_status_text_reports_missing_and_complete():
    from image_drawer.gui.storage_panel import MISSING_DIR_STATUS, UsageReport

    ok = UsageReport(usage={}, teacher_exists=True, incomplete=False)
    assert "容量を数えました" in status_text(ok)
    missing = UsageReport(usage={}, teacher_exists=False, incomplete=False)
    assert status_text(missing) == MISSING_DIR_STATUS
