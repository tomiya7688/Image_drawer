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
        {"format": se.FORMAT_NAME, "version": 1.0, "settings": {}},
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


def _temporary_files(folder):
    return list(folder.glob(".settings-export-*"))


def test_export_keeps_existing_file_with_tmp_suffix(tmp_path):
    source = tmp_path / "exported.json.tmp"
    _write_settings(source, {"teacher_out": "D:/out"})
    original = source.read_bytes()

    se.export_settings(source, tmp_path / "exported.json")

    assert source.read_bytes() == original
    assert _temporary_files(tmp_path) == []


def _fail_link(*_args, **_kwargs):
    raise OSError("hard link unsupported")


def test_export_does_not_overwrite_file_created_after_check(tmp_path, monkeypatch):
    destination = tmp_path / "exported.json"
    real_link = se.os.link

    def link_after_other_writer(source, target):
        destination.write_text("other writer", encoding="utf-8")
        real_link(source, target)

    monkeypatch.setattr(se.os, "link", link_after_other_writer)

    with pytest.raises(se.SettingsExportError):
        se.export_settings(tmp_path / "missing.json", destination)

    assert destination.read_text(encoding="utf-8") == "other writer"
    assert _temporary_files(tmp_path) == []


def test_export_without_hard_link_support(tmp_path, monkeypatch):
    source = tmp_path / "gui_settings.json"
    _write_settings(source, {"teacher_out": "D:/out"})
    destination = tmp_path / "exported.json"
    monkeypatch.setattr(se.os, "link", _fail_link)

    assert se.export_settings(source, destination) == 1
    assert se.import_settings(destination) == {"teacher_out": "D:/out"}
    assert _temporary_files(tmp_path) == []


def test_export_without_hard_link_support_keeps_existing_file(tmp_path, monkeypatch):
    destination = tmp_path / "exported.json"

    def fail_after_other_writer(*_args):
        destination.write_text("other writer", encoding="utf-8")
        _fail_link()

    monkeypatch.setattr(se.os, "link", fail_after_other_writer)

    with pytest.raises(se.SettingsExportError):
        se.export_settings(tmp_path / "missing.json", destination)

    assert destination.read_text(encoding="utf-8") == "other writer"
    assert _temporary_files(tmp_path) == []


def test_cleanup_keeps_other_writers_file_after_write_failure(tmp_path, monkeypatch):
    source = tmp_path / "gui_settings.json"
    _write_settings(source, {"teacher_out": "D:/out"})
    destination = tmp_path / "exported.json"
    real_open = open

    class ReplacedThenFailingStream:
        """書き込みの直前に別の書き手が出力先を差し替え、書き込みを失敗させる模擬ストリーム。"""

        def __init__(self, stream):
            self._stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self._stream.close()
            return False

        def fileno(self):
            return self._stream.fileno()

        def write(self, _data):
            self._stream.close()
            destination.unlink()
            destination.write_text("other writer", encoding="utf-8")
            raise OSError("disk full")

    def open_then_replace(path, mode, *args, **kwargs):
        stream = real_open(path, mode, *args, **kwargs)
        return ReplacedThenFailingStream(stream)

    monkeypatch.setattr(se.os, "link", _fail_link)
    monkeypatch.setattr(se, "open", open_then_replace, raising=False)

    with pytest.raises(se.SettingsExportError):
        se.export_settings(source, destination)

    assert destination.read_text(encoding="utf-8") == "other writer"


def test_cleanup_keeps_other_writer_when_inode_is_reused(tmp_path, monkeypatch):
    # Linux では削除直後に同じinode番号が再利用されうる。識別情報が一致しても、
    # 内容が自分の書こうとした内容と違えば、別の書き手のファイルとして残すことを確かめる。
    source = tmp_path / "gui_settings.json"
    _write_settings(source, {"teacher_out": "D:/out"})
    destination = tmp_path / "exported.json"
    real_open = open

    class ReusedInodeThenFailingStream:
        """書き込み時に別の書き手が同じinodeでファイルを作り直し、書き込みを失敗させる模擬ストリーム。"""

        def __init__(self, stream):
            self._stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self._stream.close()
            return False

        def fileno(self):
            return self._stream.fileno()

        def write(self, _data):
            self._stream.close()
            destination.unlink()
            destination.write_text("other writer", encoding="utf-8")
            raise OSError("disk full")

    def open_then_replace(path, mode, *args, **kwargs):
        return ReusedInodeThenFailingStream(real_open(path, mode, *args, **kwargs))

    # 識別情報は常に同じ値を返す（inode再利用の模擬）
    monkeypatch.setattr(se, "_file_identity", lambda _info: (1, 42))
    monkeypatch.setattr(se.os, "link", _fail_link)
    monkeypatch.setattr(se, "open", open_then_replace, raising=False)

    with pytest.raises(se.SettingsExportError):
        se.export_settings(source, destination)

    assert destination.read_text(encoding="utf-8") == "other writer"


def test_cleanup_removes_own_partial_file_after_write_failure(tmp_path, monkeypatch):
    # 自分が書いた途中の内容（書こうとした内容の先頭部分）だけなら、自分のファイルとして消す。
    source = tmp_path / "gui_settings.json"
    _write_settings(source, {"teacher_out": "D:/out"})
    destination = tmp_path / "exported.json"
    real_open = open

    class PartialThenFailingStream:
        def __init__(self, stream):
            self._stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self._stream.close()
            return False

        def fileno(self):
            return self._stream.fileno()

        def write(self, data):
            self._stream.write(data[:5])
            self._stream.flush()
            raise OSError("disk full")

    def open_partial(path, mode, *args, **kwargs):
        return PartialThenFailingStream(real_open(path, mode, *args, **kwargs))

    monkeypatch.setattr(se.os, "link", _fail_link)
    monkeypatch.setattr(se, "open", open_partial, raising=False)

    with pytest.raises(se.SettingsExportError):
        se.export_settings(source, destination)

    assert not destination.exists()
    assert _temporary_files(tmp_path) == []


def test_export_and_import_share_size_limit(tmp_path):
    source = tmp_path / "gui_settings.json"
    overhead = len(se._encode_document({"v": ""}))
    value = "x" * (se._MAX_FILE_BYTES - overhead)
    _write_settings(source, {"v": value})
    destination = tmp_path / "exported.json"

    se.export_settings(source, destination)

    assert destination.stat().st_size == se._MAX_FILE_BYTES
    assert se.import_settings(destination) == {"v": value}

    _write_settings(source, {"v": value + "x"})
    with pytest.raises(se.SettingsExportError):
        se.export_settings(source, tmp_path / "too_large.json")
    assert not (tmp_path / "too_large.json").exists()
    assert _temporary_files(tmp_path) == []


def test_import_rejects_file_over_size_limit(tmp_path):
    path = tmp_path / "padded.json"
    data = se._encode_document({})
    path.write_bytes(data.ljust(se._MAX_FILE_BYTES, b" "))
    assert se.import_settings(path) == {}

    path.write_bytes(data.ljust(se._MAX_FILE_BYTES + 1, b" "))
    with pytest.raises(se.SettingsExportError):
        se.import_settings(path)


def test_import_rejects_invalid_utf8(tmp_path):
    path = tmp_path / "binary.json"
    path.write_bytes(b"\xff\xfe\x00")

    with pytest.raises(se.SettingsExportError):
        se.import_settings(path)


def test_export_rejects_unencodable_string(tmp_path):
    source = tmp_path / "gui_settings.json"
    source.write_text('{"value": "\\ud800"}', encoding="utf-8")

    with pytest.raises(se.SettingsExportError):
        se.export_settings(source, tmp_path / "exported.json")
    assert not (tmp_path / "exported.json").exists()


def test_non_finite_numbers_are_excluded(tmp_path):
    source = tmp_path / "gui_settings.json"
    source.write_text(
        '{"a": NaN, "b": Infinity, "c": -Infinity, "d": 1e309, "e": 1.5}',
        encoding="utf-8",
    )
    destination = tmp_path / "exported.json"

    assert se.export_settings(source, destination) == 1
    assert se.import_settings(destination) == {"e": 1.5}

    hand_made = tmp_path / "hand_made.json"
    hand_made.write_text(
        '{"format": "image_drawer_settings", "version": 1, "settings": {"a": NaN}}',
        encoding="utf-8",
    )
    assert se.import_settings(hand_made) == {}


def test_unreadable_source_is_not_exported(tmp_path, monkeypatch):
    source = tmp_path / "settings.json"
    destination = tmp_path / "export.json"

    def deny_read(self, *args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(type(source), "read_text", deny_read)
    with pytest.raises(se.SettingsExportError):
        se.export_settings(source, destination)
    assert not destination.exists()
