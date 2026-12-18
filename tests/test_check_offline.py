"""scripts/check_offline.py の検出と許可リストの判定を、一時フォルダで確かめる。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "check_offline.py"


def _load_script():
    """check_offline.py を、パッケージ外のスクリプトとして読み込む。

    {
      処理: [importlib でファイルから直接モジュールを作り、実行して返す],
      引数: [],
      戻り値: "check_offline モジュール"
    }
    """
    spec = importlib.util.spec_from_file_location("check_offline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # dataclass は実行中に sys.modules から自モジュールを引くため、先に登録する。
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check_offline = _load_script()


def _make_tree(root: Path, files: dict[str, str]) -> None:
    """一時フォルダに image_drawer 配下のファイルを作る。

    {
      処理: [相対パスごとに親フォルダを作り、UTF-8で本文を書く],
      引数: {root: 作成先のルート, files: 相対パスと本文の対応},
      戻り値: "[]"
    }
    """
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def test_fake_urllib_module_is_reported_and_exits_1(tmp_path: Path, capsys) -> None:
    """urllib を import するモジュールが未許可として報告され、終了コード1になることを確かめる。"""
    _make_tree(
        tmp_path,
        {
            "image_drawer/fake.py": "import urllib.request\n\ndef send():\n    return urllib.request.urlopen('https://example.com')\n",
        },
    )
    code = check_offline.main(["--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 1
    assert "image_drawer/fake.py:1 import urllib.request" in out
    assert "image_drawer/fake.py:4 call urlopen" in out


def test_allowlisted_path_exits_0(tmp_path: Path, capsys) -> None:
    """許可リストに理由つきで載せたパスは、検出があっても終了コード0になることを確かめる。"""
    _make_tree(
        tmp_path,
        {"image_drawer/fake.py": "import urllib.request\n"},
    )
    allowlist = tmp_path / "docs" / "developers" / "offline_allowlist.txt"
    allowlist.parent.mkdir(parents=True)
    allowlist.write_text(
        "# コメント\nimage_drawer/fake.py 利用者が押した時だけ通信する\n", encoding="utf-8"
    )
    code = check_offline.main(["--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "[許可] image_drawer/fake.py:1 import urllib.request" in out
    assert "未許可 0 件" in out


def test_parse_only_urllib_and_local_imports_pass(tmp_path: Path) -> None:
    """urllib.parse だけを使うモジュールと、相対importは通信扱いにせず終了コード0になることを確かめる。"""
    _make_tree(
        tmp_path,
        {
            "image_drawer/pure.py": "from urllib.parse import urlsplit\nfrom . import other\n",
            "image_drawer/other.py": "X = 1\n",
        },
    )
    assert check_offline.main(["--root", str(tmp_path)]) == 0


def test_subprocess_curl_is_reported(tmp_path: Path, capsys) -> None:
    """subprocess で curl を呼ぶコードが検出されることを確かめる。"""
    _make_tree(
        tmp_path,
        {
            "image_drawer/shell.py": "import subprocess\nsubprocess.run(['curl', 'https://example.com'])\n"
        },
    )
    assert check_offline.main(["--root", str(tmp_path)]) == 1
    assert "run(curl)" in capsys.readouterr().out
    hits = check_offline.find_hits_in_source(
        "import subprocess\nsubprocess.run(['curl', 'https://example.com'])\n", "x.py"
    )
    assert [hit.detail for hit in hits] == ["run(curl)"]


def test_allowlist_line_without_reason_is_an_error(tmp_path: Path, capsys) -> None:
    """理由の無い許可リストの行は、終了コード2の入力エラーになることを確かめる。"""
    _make_tree(tmp_path, {"image_drawer/ok.py": "X = 1\n"})
    allowlist = tmp_path / "docs" / "developers" / "offline_allowlist.txt"
    allowlist.parent.mkdir(parents=True)
    allowlist.write_text("image_drawer/ok.py\n", encoding="utf-8")
    assert check_offline.main(["--root", str(tmp_path)]) == 2
    assert "理由がありません" in capsys.readouterr().out


@pytest.mark.parametrize("module", ["socket", "http.client", "requests", "httpx"])
def test_network_module_names_are_detected(module: str) -> None:
    """通信系モジュールの名前が、import文として検出されることを確かめる。"""
    hits = check_offline.find_hits_in_source(f"import {module}\n", "x.py")
    assert [hit.detail for hit in hits] == [module]
