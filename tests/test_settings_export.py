"""設定の書き出しと読み込み（image_drawer.settings_export）のテスト。"""

from __future__ import annotations

import json

import pytest

from image_drawer import settings_export as se


def _write_settings(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def test_export_then_import_round_trip(tmp_path):
    source = tmp_path / "gui_settings.json"
    _write_settings(source, {"teacher_out": "D:/out", "teacher_list": "D:/list.txt"})
    destination = tmp_path / "exported.json"

    count = se.export_settings(source, destination)
    settings = se.import_settings(destination)

    assert count == 2
    assert settings == {"teacher_out": "D:/out", "teacher_list": "D:/list.txt"}
    document = json.loads(destination.read_text(encoding="utf-8"))
    assert document["format"] == se.FORMAT_NAME
    assert document["version"] == se.FORMAT_VERSION


def test_export_excludes_secret_looking_keys(tmp_path):
    source = tmp_path / "gui_settings.json"
    _write_settings(
        source,
        {
            "teacher_out": "D:/out",
            "api_key": "SECRET-1",
            "Access_Token": "SECRET-2",
            "db-password": "SECRET-3",
            "APIKEY": "SECRET-4",
        },
    )
    destination = tmp_path / "exported.json"

    se.export_settings(source, destination)

    text = destination.read_text(encoding="utf-8")
    for leaked in ("SECRET-1", "SECRET-2", "SECRET-3", "SECRET-4"):
        assert leaked not in text
    assert se.import_settings(destination) == {"teacher_out": "D:/out"}


def test_import_drops_secret_keys_and_nested_values(tmp_path):
    destination = tmp_path / "hand_made.json"
    _write_settings(
        destination,
        {
            "format": se.FORMAT_NAME,
            "version": se.FORMAT_VERSION,
            "settings": {"teacher_out": "D:/out", "token": "SECRET", "nested": {"a": 1}},
        },
    )

    assert se.import_settings(destination) == {"teacher_out": "D:/out"}


def test_export_without_source_writes_empty_settings(tmp_path):
    destination = tmp_path / "exported.json"

    count = se.export_settings(tmp_path / "missing.json", destination)

    assert count == 0
    assert se.import_settings(destination) == {}


def test_export_refuses_to_overwrite_existing_file(tmp_path):
    source = tmp_path / "gui_settings.json"
    _write_settings(source, {"teacher_out": "D:/out"})
    destination = tmp_path / "exported.json"
    destination.write_text("keep me", encoding="utf-8")

    with pytest.raises(se.SettingsExportError):
        se.export_settings(source, destination)

    assert destination.read_text(encoding="utf-8") == "keep me"


def test_export_rejects_broken_source_json(tmp_path):
    source = tmp_path / "gui_settings.json"
    source.write_text("{broken", encoding="utf-8")

    with pytest.raises(se.SettingsExportError):
        se.export_settings(source, tmp_path / "exported.json")
    assert not (tmp_path / "exported.json").exists()


def test_import_rejects_broken_json(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text('{"format": ', encoding="utf-8")

    with pytest.raises(se.SettingsExportError):
        se.import_settings(broken)


@pytest.mark.parametrize(
    "document",
    [
        [],
        {"format": "other", "version": se.FORMAT_VERSION, "settings": {}},
        {"format": se.FORMAT_NAME, "version": 99, "settings": {}},
        {"format": se.FORMAT_NAME, "version": True, "settings": {}},
        {"format": se.FORMAT_NAME, "version": se.FORMAT_VERSION, "settings": []},
    ],
)
def test_import_rejects_wrong_shape(tmp_path, document):
    path = tmp_path / "wrong.json"
    _write_settings(path, document)

    with pytest.raises(se.SettingsExportError):
        se.import_settings(path)


def test_import_rejects_missing_file(tmp_path):
    with pytest.raises(se.SettingsExportError):
        se.import_settings(tmp_path / "none.json")
