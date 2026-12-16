"""導入前の環境確認（preflight）の判定とCLIの終了コードを確かめるテスト。

- パッケージは find_spec を差し替え、実際の numpy などには依存しない。
- GPU は probe を差し替え、nvidia-smi を実行しない（既定 probe も subprocess.run を差し替えて確かめる）。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from image_drawer.preflight import checks
from image_drawer.preflight import cli
from image_drawer.preflight.checks import (
    STATUS_NG,
    STATUS_OK,
    STATUS_UNKNOWN,
    CheckRecord,
    check_folder,
    check_gpu,
    check_package,
    check_python,
    probe_nvidia_smi,
    run_checks,
)


# {
#   責務: [ _present_only: 指定した名前だけ導入済みとみなす find_spec を作る ]
#   処理: [ 1: 名前が集合に含まれるなら非None、それ以外は None を返す関数を作る ]
#   引数: [ names: 導入済みとみなすモジュール名 ]
#   戻り値: [ find_spec 相当の関数 ]
# }
def _present_only(*names: str):
    present = set(names)

    def find_spec(module: str) -> Any:
        return object() if module in present else None

    return find_spec


# {
#   責務: [ _all_ok_checker: 全項目 OK になる確認結果を返す checker を作る ]
#   処理: [ 1: 必須項目だけを OK にした CheckRecord の列を返す関数を作る ]
#   戻り値: [ checker 相当の関数 ]
# }
def _all_ok_checker():
    def checker(model_dir, image_dir):
        return [CheckRecord("Python", True, STATUS_OK, "Python 3.12.4", "")]

    return checker


# {
#   責務: [ test_python_version_below_311_is_ng: 3.11 未満が NG になることを確かめる ]
#   処理: [ 1: 3.10 を渡して NG と直し方を確かめる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_python_version_below_311_is_ng() -> None:
    record = check_python((3, 10, 9))
    assert record.status == STATUS_NG
    assert record.required is True
    assert "3.10.9" in record.detail
    assert record.fix == "Python 3.11 以上を入れる"


def test_python_version_311_is_ok() -> None:
    record = check_python((3, 11, 0))
    assert record.status == STATUS_OK
    assert record.detail == "Python 3.11.0"


def test_python_version_312_detail_uses_three_parts() -> None:
    record = check_python((3, 12, 4, "final", 0))
    assert record.status == STATUS_OK
    assert record.detail == "Python 3.12.4"


def test_required_package_missing_is_ng_with_fix() -> None:
    record = check_package("numpy", "numpy", True, "fix-x", _present_only())
    assert record.status == STATUS_NG
    assert record.required is True
    assert record.detail == "未導入"
    assert record.fix == "fix-x"


def test_required_package_present_is_ok() -> None:
    record = check_package("numpy", "numpy", True, "fix-x", _present_only("numpy"))
    assert record.status == STATUS_OK
    assert record.fix == ""


def test_optional_package_missing_is_ng_but_not_required() -> None:
    record = check_package("torch", "torch", False, "fix-t", _present_only())
    assert record.status == STATUS_NG
    assert record.required is False
    assert record.detail == "未導入"


def test_package_find_spec_error_counts_as_missing() -> None:
    def broken(module: str) -> Any:
        raise ValueError("no __spec__")

    record = check_package("Pillow", "PIL", True, "fix-p", broken)
    assert record.status == STATUS_NG


def test_gpu_probe_result_is_ok() -> None:
    record = check_gpu(lambda: "GPU 0: Fake")
    assert record.status == STATUS_OK
    assert record.required is False
    assert record.detail == "GPU 0: Fake"


def test_gpu_probe_none_is_unknown_and_not_required() -> None:
    record = check_gpu(lambda: None)
    assert record.status == STATUS_UNKNOWN
    assert record.required is False


def test_default_gpu_probe_missing_binary_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(checks.subprocess, "run", missing)
    assert probe_nvidia_smi() is None
    assert check_gpu(probe_nvidia_smi).status == STATUS_UNKNOWN


def test_default_gpu_probe_timeout_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def slow(args: list[str], **kwargs: Any) -> None:
        seen["timeout"] = kwargs.get("timeout")
        raise subprocess.TimeoutExpired(cmd=args, timeout=kwargs.get("timeout"))

    monkeypatch.setattr(checks.subprocess, "run", slow)
    assert probe_nvidia_smi() is None
    assert seen["timeout"] == 5


def test_default_gpu_probe_nonzero_exit_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    def failed(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 9, stdout="", stderr="err")

    monkeypatch.setattr(checks.subprocess, "run", failed)
    assert probe_nvidia_smi() is None


def test_default_gpu_probe_parses_first_line(monkeypatch: pytest.MonkeyPatch) -> None:
    out = "GPU 0: Fake Card (UUID: GPU-0000)\nGPU 1: Other (UUID: GPU-1111)\n"

    def ok(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args, 0, stdout=out, stderr="")

    monkeypatch.setattr(checks.subprocess, "run", ok)
    assert probe_nvidia_smi() == "GPU 0: Fake Card"


def test_model_folder_missing_is_ng(tmp_path: Path) -> None:
    record = check_folder("モデルフォルダ", tmp_path / "none", "fix-m")
    assert record.status == STATUS_NG
    assert record.fix == "fix-m"


def test_model_folder_that_is_a_file_is_ng(tmp_path: Path) -> None:
    target = tmp_path / "file.bin"
    target.write_bytes(b"x")
    assert check_folder("モデルフォルダ", target, "fix-m").status == STATUS_NG


def test_model_folder_empty_is_ng(tmp_path: Path) -> None:
    assert check_folder("モデルフォルダ", tmp_path, "fix-m").status == STATUS_NG


def test_model_folder_with_file_is_ok(tmp_path: Path) -> None:
    (tmp_path / "weights.bin").write_bytes(b"x")
    record = check_folder("モデルフォルダ", tmp_path, "fix-m")
    assert record.status == STATUS_OK
    assert record.fix == ""


def test_image_folder_without_supported_images_is_ng(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    record = check_folder("画像フォルダ", tmp_path, "fix-i", suffixes=checks.EXTENSIONS)
    assert record.status == STATUS_NG


def test_image_folder_with_uppercase_png_is_ok(tmp_path: Path) -> None:
    (tmp_path / "A.PNG").write_bytes(b"x")
    record = check_folder("画像フォルダ", tmp_path, "fix-i", suffixes=checks.EXTENSIONS)
    assert record.status == STATUS_OK


def test_image_folder_finds_image_in_subfolder(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "b.jpeg").write_bytes(b"x")
    record = check_folder("画像フォルダ", tmp_path, "fix-i", suffixes=checks.EXTENSIONS)
    assert record.status == STATUS_OK


def test_run_checks_skips_folders_when_not_given() -> None:
    records = run_checks(
        find_spec=_present_only("numpy", "PIL"), python_version=(3, 12, 0), gpu_probe=lambda: None
    )
    names = [r.name for r in records]
    assert "モデルフォルダ" not in names
    assert "画像フォルダ" not in names
    assert names[:2] == ["Python", "numpy"]


def test_run_checks_includes_folders_when_given(tmp_path: Path) -> None:
    records = run_checks(
        tmp_path / "model",
        tmp_path / "images",
        find_spec=_present_only("numpy", "PIL"),
        python_version=(3, 12, 0),
        gpu_probe=lambda: None,
    )
    by_name = {r.name: r for r in records}
    assert by_name["モデルフォルダ"].status == STATUS_NG
    assert by_name["画像フォルダ"].status == STATUS_NG


def test_cli_all_ok_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main([], checker=_all_ok_checker())
    out = capsys.readouterr().out
    assert code == 0
    assert "[OK]   Python Python 3.12.4" in out


def test_cli_required_ng_exits_one(capsys: pytest.CaptureFixture[str]) -> None:
    def checker(model_dir, image_dir):
        return [
            CheckRecord("numpy", True, STATUS_NG, "未導入", 'pip install ".[dataset]"'),
            CheckRecord("GPU", False, STATUS_UNKNOWN, "見つからない", ""),
        ]

    code = cli.main([], checker=checker)
    out = capsys.readouterr().out
    assert code == 1
    assert '[NG]   numpy 未導入（必須） → pip install ".[dataset]"' in out
    assert "[未確認] GPU 見つからない" in out


def test_cli_optional_ng_and_unknown_still_exit_zero() -> None:
    def checker(model_dir, image_dir):
        return [
            CheckRecord("Python", True, STATUS_OK, "Python 3.12.4", ""),
            CheckRecord("torch", False, STATUS_NG, "未導入", "fix-t"),
            CheckRecord("GPU", False, STATUS_UNKNOWN, "見つからない", ""),
        ]

    assert cli.main([], checker=checker) == 0


def test_cli_json_output_is_array_of_records(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["--json"], checker=_all_ok_checker())
    data = json.loads(capsys.readouterr().out)
    assert code == 0
    assert data == [
        {"name": "Python", "required": True, "status": "OK", "detail": "Python 3.12.4", "fix": ""}
    ]


def test_cli_passes_folder_arguments_to_checker(tmp_path: Path) -> None:
    received: dict[str, Any] = {}

    def checker(model_dir, image_dir):
        received["model"] = model_dir
        received["image"] = image_dir
        return []

    cli.main(["--model-dir", str(tmp_path), "--image-dir", str(tmp_path)], checker=checker)
    assert received == {"model": tmp_path, "image": tmp_path}
