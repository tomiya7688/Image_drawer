"""受け渡し用ZIPの分割(上限・連番・SHA-256・元画像の非変更)のテスト。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

PIL = pytest.importorskip("PIL.Image")
np = pytest.importorskip("numpy")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_cloud_pack.py"


def _load():
    spec = importlib.util.spec_from_file_location("make_cloud_pack", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_cloud_pack"] = module
    spec.loader.exec_module(module)
    return module


def test_pack_splits_into_numbered_parts_under_limit(tmp_path: Path, monkeypatch) -> None:
    module = _load()
    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(0)
    for i in range(12):  # 乱数画像は圧縮が効かず、パート分割を起こしやすい
        pixels = rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)
        PIL.fromarray(pixels).save(src / f"{i}.png")
    before = {p.name: p.read_bytes() for p in src.iterdir()}
    monkeypatch.setattr(module, "PART_LIMIT", 20_000)
    manifest = module.pack(src, tmp_path / "out", 10**9, "data_test", edge=64)
    assert manifest["count"] == 12
    assert len(manifest["parts"]) >= 2
    for part in manifest["parts"]:
        path = tmp_path / "out" / part["name"]
        assert path.stat().st_size <= 20_000 + 2_000  # 上限+ZIPの見出し分
        assert hashlib.sha256(path.read_bytes()).hexdigest() == part["sha256"]
        assert zipfile.ZipFile(path).testzip() is None
    assert [p["name"] for p in manifest["parts"]][0] == "data_test_part001.zip"
    assert json.loads((tmp_path / "out" / "data_test_manifest.json").read_text())["count"] == 12
    assert {p.name: p.read_bytes() for p in src.iterdir()} == before  # 元画像は変えない


def test_total_cap_stops_packing(tmp_path: Path) -> None:
    module = _load()
    src = tmp_path / "src"
    src.mkdir()
    rng = np.random.default_rng(1)
    for i in range(10):
        PIL.fromarray(rng.integers(0, 255, (96, 96, 3), dtype=np.uint8)).save(src / f"{i}.png")
    manifest = module.pack(src, tmp_path / "out", 25_000, "data_cap", edge=64)
    assert 0 < manifest["count"] < 10
    assert manifest["bytes"] <= 25_000
