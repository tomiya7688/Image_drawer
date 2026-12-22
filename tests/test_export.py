"""生成物と設定の書き出し（export）のテスト。

一時フォルダだけを使い、既存の作品や利用者のファイルには触れない。
"""

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from image_drawer.export import export_outputs, sanitize_settings, sha256_file
from image_drawer.export.cli import main
from image_drawer.export.core import SourceSkipped, _is_link_or_junction, _open_source_checked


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
#   責務: [ test_skips_output_under_symlinked_parent: 出力先の上位フォルダがリンクならば書き出しを拒否することを確かめる ]
#   処理: [ 1: 実フォルダへのリンクを作る 2: リンクの下の未作成の階層を出力先にして書き出しを試す 3: 例外になり、リンク先に何も増えないことを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_skips_output_under_symlinked_parent(tmp_path: Path) -> None:
    src = tmp_path / "src"
    real = tmp_path / "real_parent"
    link = tmp_path / "link_parent"
    _write(src / "a.png", b"x")
    real.mkdir()
    try:
        os.symlink(real, link, target_is_directory=True)
    except OSError:
        pytest.skip("この環境ではシンボリックリンクを作れません（Windowsは開発者モードが必要）")

    with pytest.raises(ValueError):
        export_outputs(src, link / "nested" / "out")

    assert list(real.iterdir()) == []


# {
#   責務: [ test_nested_output_without_links_writes: リンクが無い多段の出力先へ正しく書けることを確かめる ]
#   処理: [ 1: 存在しない多段の階層を出力先にして書き出す 2: 画像とマニフェストが出力先にできることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ ]
#   戻り値: [ なし ]
# }
def test_nested_output_without_links_writes(tmp_path: Path) -> None:
    src = tmp_path / "src"
    out = tmp_path / "a" / "b" / "out"
    _write(src / "a.png", b"x")

    export_outputs(src, out)

    assert (out / "a.png").read_bytes() == b"x"
    assert (out / "manifest.json").is_file()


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


# {
#   責務: [ test_cli_rejects_non_object_settings: 設定JSONが配列のとき理由を出して終了コード1になることを確かめる ]
#   処理: [ 1: 元画像と配列の設定JSONを作る 2: --settings 付きで main を呼ぶ 3: 終了コードと標準エラーを確かめる ]
#   引数: [ tmp_path: 一時フォルダ, capsys: 標準出力と標準エラーの取得 ]
#   戻り値: [ なし ]
# }
def test_cli_rejects_non_object_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "src"
    out = tmp_path / "out"
    settings = tmp_path / "settings.json"
    _write(src / "a.png", b"a")
    settings.write_text("[1, 2, 3]", encoding="utf-8")

    assert main(["--src", str(src), "--out", str(out), "--settings", str(settings)]) == 1
    assert "オブジェクト" in capsys.readouterr().err
    assert not out.exists()


# {
#   責務: [ _FakeEntry: 列挙結果の1件を真似る偽の入口 ]
#   フィールド: [ name: 名前, path: パス文字列, _link: リンクとして扱うか ]
#   補足: [ リンクを作れない環境でも列挙の振る舞いを試すために使う ]
# }
class _FakeEntry:
    def __init__(self, name: str, path: Path) -> None:
        self.name = name
        self.path = str(path)
        self._link = False

    def is_symlink(self) -> bool:
        return self._link

    def is_file(self, follow_symlinks: bool = True) -> bool:
        return True


# {
#   責務: [ _patch_scandir: 元フォルダの列挙結果を偽の一覧に差し替える ]
#   処理: [ 1: 与えた名前から偽の入口の一覧を作る 2: os.scandir を差し替える ]
#   引数: [ monkeypatch: 差し替え用, src: 元フォルダ, names: 列挙に出す名前の一覧 ]
#   戻り値: [ なし ]
#   副作用: [ テスト終了時に monkeypatch が元へ戻す ]
# }
def _patch_scandir(monkeypatch: pytest.MonkeyPatch, src: Path, names: list[str]) -> None:
    entries = [_FakeEntry(name, src / name) for name in names]

    class _FakeScandir:
        def __enter__(self) -> list[_FakeEntry]:
            return entries

        def __exit__(self, *_exc: object) -> None:
            return None

    monkeypatch.setattr("image_drawer.export.core.os.scandir", lambda _path: _FakeScandir())


# {
#   責務: [ test_case_only_name_collision_skips_second: 大文字小文字だけが違う同名は後の1件を書かず、理由を記録することを確かめる ]
#   処理: [ 1: Shot.png の実ファイルを作り、列挙に shot.PNG を足す 2: 書き出す 3: 先の1件だけ複写され、後の1件が理由付きで skipped に入り、出力先に増えていないことを確かめる ]
#   引数: [ tmp_path: 一時フォルダ, monkeypatch: 差し替え用 ]
#   戻り値: [ なし ]
#   補足: [ 大文字小文字を区別するファイルシステムでも同じ結果になるよう列挙を差し替える。シンボリックリンクは使わない ]
# }
def test_case_only_name_collision_skips_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src"
    out = tmp_path / "out"
    _write(src / "Shot.png", b"first")
    _patch_scandir(monkeypatch, src, ["Shot.png", "shot.PNG"])

    manifest = export_outputs(src, out)

    assert [entry["name"] for entry in manifest["files"]] == ["Shot.png"]
    assert (out / "Shot.png").read_bytes() == b"first"
    assert len(manifest["skipped"]) == 1
    skipped = manifest["skipped"][0]
    assert skipped["name"] == "shot.PNG"
    assert "Shot.png" in skipped["reason"]
    # pathlib は os.scandir を使うため、差し替えの影響を避けて os.listdir で数える
    assert sorted(os.listdir(out)) == ["Shot.png", "manifest.json"]


# {
#   責務: [ test_replaced_source_is_skipped_and_recorded: 検査の時点で元が別のものに変わっていたら書かず、理由を記録することを確かめる ]
#   処理: [ 1: 元の実ファイルを作る 2: 検査時に「リンク」または「別の実体」に見えるよう lstat を差し替える 3: 書き出し、画像が書かれず理由が記録され、マニフェストは作られることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ, monkeypatch: 差し替え用, kind: 差し替えの種類 ]
#   戻り値: [ なし ]
#   補足: [ 開いた後の差し替えを、リンクを作らずに再現する ]
# }
@pytest.mark.parametrize("kind", ["link", "other_object"])
def test_replaced_source_is_skipped_and_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    src = tmp_path / "src"
    out = tmp_path / "out"
    _write(src / "a.png", b"data")
    real = os.lstat(src / "a.png")
    if kind == "link":
        # リンクとして見える（種類がシンボリックリンク）
        fake = SimpleNamespace(st_mode=stat.S_IFLNK, st_dev=real.st_dev, st_ino=real.st_ino)
    else:
        # 通常ファイルだが、開いた実体とは別の番号（ino）
        fake = SimpleNamespace(st_mode=real.st_mode, st_dev=real.st_dev, st_ino=real.st_ino + 1)
    monkeypatch.setattr("image_drawer.export.core._lstat_source", lambda _path: fake)

    manifest = export_outputs(src, out)

    assert manifest["files"] == []
    assert [entry["name"] for entry in manifest["skipped"]] == ["a.png"]
    assert "別のもの" in manifest["skipped"][0]["reason"]
    assert not (out / "a.png").exists()
    assert (out / "manifest.json").exists()


# {
#   責務: [ test_sanitize_removes_secret_keys_inside_tuple: タプルの中の辞書からも秘密キーを除くことを確かめる ]
#   処理: [ 1: タプルの中に秘密キーを持つ辞書を入れる 2: 秘密が消え、結果もタプルのままであることを確かめる 3: 元の設定は変わらないことを確かめる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_sanitize_removes_secret_keys_inside_tuple() -> None:
    settings = {"pair": ({"api_key": "x", "keep": 1}, "v")}

    clean = sanitize_settings(settings)

    assert clean == {"pair": ({"keep": 1}, "v")}
    assert isinstance(clean["pair"], tuple)
    assert settings["pair"][0] == {"api_key": "x", "keep": 1}


# {
#   責務: [ test_junction_detected_with_attribute_path: Python 3.11 相当の属性判定でジャンクションを検出することを確かめる ]
#   処理: [ 1: 実フォルダへのジャンクションを mklink /J で作る 2: 3.12未満の判定経路に切り替える 3: ジャンクションは真、通常フォルダは偽になることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ, monkeypatch: 判定経路の切替え用 ]
#   戻り値: [ なし ]
#   補足: [ Windows 以外では実行しない。後始末で os.rmdir によりジャンクションだけを消す ]
# }
@pytest.mark.skipif(sys.platform != "win32", reason="ジャンクションは Windows の機能")
def test_junction_detected_with_attribute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    junction = tmp_path / "junction"
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(junction), str(target)],
        check=True,
        capture_output=True,
    )
    monkeypatch.setattr("image_drawer.export.core._HAS_IS_JUNCTION", False)
    try:
        assert _is_link_or_junction(junction) is True
        assert _is_link_or_junction(target) is False
    finally:
        os.rmdir(junction)


# {
#   責務: [ test_attribute_failure_is_treated_as_link: 属性の取得に失敗したら安全側でリンク扱いにすることを確かめる ]
#   処理: [ 1: 3.12未満の判定経路に切り替える 2: 属性の取得が失敗するようにする 3: 通常フォルダでも真（リンク扱い）になることを確かめる ]
#   引数: [ tmp_path: 一時フォルダ, monkeypatch: 判定経路と失敗の差し替え用 ]
#   戻り値: [ なし ]
# }
@pytest.mark.skipif(sys.platform != "win32", reason="属性による判定は Windows の経路")
def test_attribute_failure_is_treated_as_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "folder"
    folder.mkdir()
    monkeypatch.setattr("image_drawer.export.core._HAS_IS_JUNCTION", False)

    def _fail(_path: Path) -> int:
        raise OSError("属性を取得できない")

    monkeypatch.setattr("image_drawer.export.core._reparse_attributes", _fail)

    assert _is_link_or_junction(folder) is True


# {
#   責務: [ test_directory_replacing_source_is_skipped_before_fdopen: 元がディレクトリに置き換わっていたら IsADirectoryError ではなく飛ばすことを確かめる ]
#   処理: [ 1: ディレクトリを元画像の名前で作る 2: 開く前の確認だけ通常ファイルに見せる 3: 開くと SourceSkipped になり、他の例外にならないことを確かめる ]
#   引数: [ tmp_path: 一時フォルダ, monkeypatch: lstat の差し替え用 ]
#   戻り値: [ なし ]
#   補足: [ Windows では open 自体が拒否され、Linux では fstat で判定される。どちらも SourceSkipped になる ]
# }
def test_directory_replacing_source_is_skipped_before_fdopen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "a.png"
    folder.mkdir()
    real = os.lstat(folder)
    fake = SimpleNamespace(st_mode=stat.S_IFREG | 0o644, st_dev=real.st_dev, st_ino=real.st_ino)
    monkeypatch.setattr("image_drawer.export.core._lstat_source", lambda _path: fake)

    with pytest.raises(SourceSkipped):
        _open_source_checked(folder)
