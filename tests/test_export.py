"""生成物と設定の書き出し（export）のテスト。

一時フォルダだけを使い、既存の作品や利用者のファイルには触れない。
"""

import hashlib
import json
import os
from pathlib import Path

import pytest

from image_drawer.export import export_outputs, sanitize_settings, sha256_file
from image_drawer.export.cli import main


# {
#   責務: [ _write: テスト用のファイルを親フォルダごと作る ]
#   処理: [ 1: 親フォルダを作る 2: バイト列を書く ]
#   引数: [ path: 作るファイル, data: 書くバイト列 ]
#   戻り値: [ なし ]
# }
def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


# {
#   責務: [ test_copies_files_and_manifest_with_correct_sha256: 画像と設定が複写され、マニフェストのSHA-256・サイズが実物と一致することを確かめる ]
#   処理: [ 1: 画像2件と画像でないファイルを置く 2: 書き出す 3: 複写先の内容・マニフェストの値を実ファイルの計算と比べる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_copies_files_and_manifest_with_correct_sha256(tmp_path: Path) -> None:
    src = tmp_path / "src"
    out = tmp_path / "out"
    _write(src / "a.png", b"png-data")
    _write(src / "b.JPG", b"jpg-data-longer")
    _write(src / "note.txt", b"not an image")

    manifest = export_outputs(src, out, settings={"width": 512})

    names = sorted(entry["name"] for entry in manifest["files"])
    assert names == ["a.png", "b.JPG", "settings.json"]
    assert (out / "a.png").read_bytes() == b"png-data"
    assert not (out / "note.txt").exists()

    saved = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert saved == manifest
    for entry in saved["files"]:
        target = out / entry["name"]
        assert entry["sha256"] == hashlib.sha256(target.read_bytes()).hexdigest()
        assert entry["sha256"] == sha256_file(target)
        assert entry["size"] == target.stat().st_size


# {
#   責務: [ test_refuses_to_overwrite_existing_file: 既存ファイルを上書きせず、何も書かずに失敗することを確かめる ]
#   処理: [ 1: 出力先に同名の画像を置く 2: 書き出しを試す 3: 例外と既存内容の不変、他のファイルが増えていないことを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_refuses_to_overwrite_existing_file(tmp_path: Path) -> None:
    src = tmp_path / "src"
    out = tmp_path / "out"
    _write(src / "a.png", b"new")
    _write(out / "a.png", b"keep me")

    with pytest.raises(FileExistsError):
        export_outputs(src, out)

    assert (out / "a.png").read_bytes() == b"keep me"
    assert not (out / "manifest.json").exists()


# {
#   責務: [ test_refuses_to_overwrite_manifest: 既存のマニフェストも上書きしないことを確かめる ]
#   処理: [ 1: 出力先に manifest.json を置く 2: 書き出しを試す 3: 例外と既存内容の不変を確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_refuses_to_overwrite_manifest(tmp_path: Path) -> None:
    src = tmp_path / "src"
    out = tmp_path / "out"
    _write(src / "a.png", b"new")
    _write(out / "manifest.json", b"old")

    with pytest.raises(FileExistsError):
        export_outputs(src, out)

    assert (out / "manifest.json").read_bytes() == b"old"
    assert not (out / "a.png").exists()


# {
#   責務: [ test_skips_symlinks: 元フォルダのシンボリックリンクを書き出さず、リンク先を読まないことを確かめる ]
#   処理: [ 1: 画像へのリンクと実画像を置く 2: 書き出す 3: リンクの複写が無いことを確かめる。リンクが作れない環境では飛ばす ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_skips_symlinks(tmp_path: Path) -> None:
    src = tmp_path / "src"
    out = tmp_path / "out"
    secret_dir = tmp_path / "elsewhere"
    _write(secret_dir / "private.png", b"outside")
    _write(src / "real.png", b"inside")
    try:
        os.symlink(secret_dir / "private.png", src / "linked.png")
    except (OSError, NotImplementedError):
        pytest.skip("この環境ではシンボリックリンクを作れません")

    manifest = export_outputs(src, out)

    assert [entry["name"] for entry in manifest["files"]] == ["real.png"]
    assert not (out / "linked.png").exists()


# {
#   責務: [ test_symlink_filter_without_os_symlink: OSのリンクを作れない環境でも、列挙時にリンクを飛ばす処理を確かめる ]
#   処理: [ 1: リンクを名乗る偽の列挙結果を返すよう scandir を差し替える 2: 書き出す 3: リンクの名前が複写されないことを確かめる ]
#   引数: [ tmp_path: 一時フォルダ, monkeypatch: 差し替え用 ]
#   戻り値: [ なし ]
# }
def test_symlink_filter_without_os_symlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src"
    out = tmp_path / "out"
    _write(src / "real.png", b"inside")

    class _FakeEntry:
        def __init__(self, name: str, path: Path, link: bool) -> None:
            self.name = name
            self.path = str(path)
            self._link = link

        def is_symlink(self) -> bool:
            return self._link

        def is_file(self, follow_symlinks: bool = True) -> bool:
            return True

    fake_entries = [
        _FakeEntry("real.png", src / "real.png", False),
        _FakeEntry("linked.png", tmp_path / "elsewhere.png", True),
    ]

    class _FakeScandir:
        def __enter__(self) -> list[_FakeEntry]:
            return fake_entries

        def __exit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr("image_drawer.export.core.os.scandir", lambda _path: _FakeScandir())

    manifest = export_outputs(src, out)

    assert [entry["name"] for entry in manifest["files"]] == ["real.png"]
    assert not (out / "linked.png").exists()


# {
#   責務: [ test_skips_symlinked_output_folder: 出力先がリンクならば書き出しを拒否することを確かめる ]
#   処理: [ 1: 実フォルダへのリンクを出力先にする 2: 書き出しを試す 3: 例外になり、リンク先に何も増えないことを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_skips_symlinked_output_folder(tmp_path: Path) -> None:
    src = tmp_path / "src"
    real = tmp_path / "real_out"
    link = tmp_path / "link_out"
    _write(src / "a.png", b"x")
    real.mkdir()
    try:
        os.symlink(real, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("この環境ではシンボリックリンクを作れません")

    with pytest.raises(ValueError):
        export_outputs(src, link)

    assert list(real.iterdir()) == []


# {
#   責務: [ test_settings_contain_no_secret_keys: 設定JSONから秘密らしいキーが消えることを確かめる ]
#   処理: [ 1: 深い階層と一覧の中に秘密のキーを混ぜた設定を書き出す 2: 出力されたJSONを読み、秘密のキー名が無いことと、通常の設定が残ることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_settings_contain_no_secret_keys(tmp_path: Path) -> None:
    src = tmp_path / "src"
    out = tmp_path / "out"
    _write(src / "a.png", b"x")
    settings = {
        "theme": "light",
        "API_KEY": "should-not-leak",
        "access_token": "should-not-leak",
        "db_password": "should-not-leak",
        "provider": {"name": "local", "Secret": "should-not-leak", "model": "m1"},
        "history": [{"prompt": "cat", "Token_count": 3}],
    }

    export_outputs(src, out, settings=settings)

    saved = json.loads((out / "settings.json").read_text(encoding="utf-8"))
    text = json.dumps(saved).lower()
    for part in ("token", "key", "password", "secret"):
        assert part not in text
    assert saved["theme"] == "light"
    assert saved["provider"] == {"name": "local", "model": "m1"}
    assert saved["history"] == [{"prompt": "cat"}]
    # 元の設定は書き換えない
    assert settings["API_KEY"] == "should-not-leak"


# {
#   責務: [ test_sanitize_does_not_mutate_input: sanitize_settings が元の辞書を変えないことを確かめる ]
#   処理: [ 1: 秘密を含む辞書を渡す 2: 戻り値から秘密が消え、元の辞書は残ることを確かめる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_sanitize_does_not_mutate_input() -> None:
    original = {"keep": 1, "api_key": "x"}

    clean = sanitize_settings(original)

    assert clean == {"keep": 1}
    assert original == {"keep": 1, "api_key": "x"}


# {
#   責務: [ test_named_selection_copies_only_chosen_images: --name で選んだ画像だけを書き出すことを確かめる ]
#   処理: [ 1: 画像2件を置く 2: 1件だけ名前指定して書き出す 3: 選んでいない画像が無いことを確かめる。存在しない名前は失敗する ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_named_selection_copies_only_chosen_images(tmp_path: Path) -> None:
    src = tmp_path / "src"
    out = tmp_path / "out"
    _write(src / "a.png", b"a")
    _write(src / "b.png", b"b")

    manifest = export_outputs(src, out, names={"b.png"})

    assert [entry["name"] for entry in manifest["files"]] == ["b.png"]
    assert not (out / "a.png").exists()
    with pytest.raises(ValueError):
        export_outputs(src, tmp_path / "out2", names={"missing.png"})


# {
#   責務: [ test_cli_exit_codes: CLIが成功で0、既存ファイルがあれば1を返すことを確かめる ]
#   処理: [ 1: 正常な書き出しを実行して0を確かめる 2: 同じ出力先へもう一度実行して1を確かめる ]
#   引数: [ tmp_path: 一時フォルダ, capsys: 標準出力と標準エラーの取得 ]
#   戻り値: [ なし ]
# }
def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "src"
    out = tmp_path / "out"
    _write(src / "a.png", b"a")

    assert main(["--src", str(src), "--out", str(out)]) == 0
    assert main(["--src", str(src), "--out", str(out)]) == 1
    assert "上書き" in capsys.readouterr().err
