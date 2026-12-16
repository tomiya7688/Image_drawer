"""導入前の環境確認の判定関数。外部通信・モデル読込・画像の中身の読込みはしない。

- パッケージは find_spec で存在だけを見る（import しない）。
- GPU は nvidia-smi -L を5秒以内に実行する。取得できなければ未確認とする。
- フォルダは一覧だけを見る。画像の対応拡張子は image_drawer.dataset.normalize.EXTENSIONS を正とする。
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from image_drawer.dataset.normalize import EXTENSIONS

STATUS_OK = "OK"
STATUS_NG = "NG"
STATUS_UNKNOWN = "未確認"
GPU_TIMEOUT_SECONDS = 5
MIN_PYTHON = (3, 11)


# {
#   責務: [ CheckRecord: 1つの確認項目の結果を保持する ]
#   フィールド: [
#     name: 項目名
#     required: 必須項目かどうか
#     status: OK・NG・未確認のどれか
#     detail: 短い日本語の説明
#     fix: NG のときの直し方（1行）。不要なら空文字
#   ]
# }
@dataclass(frozen=True)
class CheckRecord:
    name: str
    required: bool
    status: str
    detail: str
    fix: str

    # {
    #   責務: [ to_dict: JSON出力用の辞書へ変換する ]
    #   処理: [ 1: dataclassの全フィールドを辞書にする ]
    #   戻り値: [ 項目名・必須・状態・説明・直し方を持つ辞書 ]
    # }
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# {
#   責務: [ check_python: Python のバージョンが 3.11 以上か判定する ]
#   処理: [ 1: 先頭3要素を major.minor.micro として整形する 2: 3.11 未満なら NG にする ]
#   引数: [ version: sys.version_info 相当のタプル ]
#   戻り値: [ 必須の確認結果 ]
# }
def check_python(version: tuple[int, ...]) -> CheckRecord:
    text = ".".join(str(part) for part in version[:3])
    if tuple(version[:2]) >= MIN_PYTHON:
        return CheckRecord("Python", True, STATUS_OK, f"Python {text}", "")
    return CheckRecord(
        "Python", True, STATUS_NG, f"Python {text}（3.11 未満）", "Python 3.11 以上を入れる"
    )


# {
#   責務: [ check_package: パッケージが導入されているか、存在だけを見て判定する ]
#   処理: [ 1: find_spec でモジュールの存在を調べる 2: 無ければ NG（必須なら必須と表示） ]
#   引数: [
#     name: 表示名（例: numpy）
#     module: import 名（例: PIL）
#     required: 必須かどうか
#     fix: NG のときの直し方
#     find_spec: モジュール名を受け取り spec または None を返す関数
#   ]
#   戻り値: [ 導入状況の確認結果 ]
# }
def check_package(
    name: str,
    module: str,
    required: bool,
    fix: str,
    find_spec: Callable[[str], Any],
) -> CheckRecord:
    try:
        found = find_spec(module) is not None
    except (ImportError, ValueError):
        found = False
    if found:
        return CheckRecord(name, required, STATUS_OK, "導入済み", "")
    # 必須・任意の区別は cli.format_line が付けるので、説明は「未導入」だけにする
    return CheckRecord(name, required, STATUS_NG, "未導入", fix)


# {
#   責務: [ probe_nvidia_smi: nvidia-smi で GPU の一覧を取る ]
#   処理: [
#     1: nvidia-smi -L を5秒の制限つきで実行する
#     2: 実行できない・時間切れ・非0終了なら None を返す
#     3: 1行目から UUID の括弧を除いた名前を返す
#   ]
#   戻り値: [ GPU の表示名。取得できなければ None ]
# }
def probe_nvidia_smi() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=GPU_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    first = (result.stdout or "").strip().splitlines()
    if not first:
        return None
    return first[0].split(" (UUID")[0].strip() or None


# {
#   責務: [ check_gpu: GPU が見つかるかを判定する。見つからなくても任意項目として扱う ]
#   処理: [ 1: 注入された probe を呼ぶ 2: 名前が得られれば OK、得られなければ未確認にする ]
#   引数: [ gpu_probe: 表示名または None を返す関数（既定は probe_nvidia_smi） ]
#   戻り値: [ GPU の確認結果（必須ではない） ]
# }
def check_gpu(gpu_probe: Callable[[], str | None] = probe_nvidia_smi) -> CheckRecord:
    name = gpu_probe()
    if name:
        return CheckRecord("GPU", False, STATUS_OK, name, "")
    return CheckRecord("GPU", False, STATUS_UNKNOWN, "nvidia-smi で見つからない（CPU で動く）", "")


# {
#   責務: [ _list_files: フォルダ配下のファイルを列挙する（シンボリックリンクは除く） ]
#   処理: [ 1: os.walk で再帰的に走査する 2: シンボリックリンクのファイルを飛ばす ]
#   引数: [ folder: 走査するフォルダ ]
#   戻り値: [ 通常ファイルのパスの列 ]
# }
def _list_files(folder: Path) -> Iterable[Path]:
    for directory, _dirs, files in os.walk(folder):
        for filename in files:
            path = Path(directory) / filename
            if not path.is_symlink():
                yield path


# {
#   責務: [ check_folder: フォルダが存在し、条件に合うファイルが1つ以上あるかを判定する ]
#   処理: [
#     1: 存在しない・フォルダでないなら NG
#     2: suffixes が無ければ任意のファイルを、あれば拡張子（小文字）が一致するものを探す
#     3: 1つも無ければ NG、あれば OK
#   ]
#   引数: [
#     name: 表示名
#     path: 確認するフォルダ
#     fix: NG のときの直し方
#     suffixes: 対象の拡張子の集合（None なら拡張子を問わない）
#   ]
#   戻り値: [ フォルダの確認結果（必須） ]
# }
def check_folder(
    name: str,
    path: Path,
    fix: str,
    suffixes: frozenset[str] | None = None,
) -> CheckRecord:
    if not path.exists():
        return CheckRecord(name, True, STATUS_NG, f"フォルダがない: {path}", fix)
    if not path.is_dir():
        return CheckRecord(name, True, STATUS_NG, f"フォルダではない: {path}", fix)
    for file_path in _list_files(path):
        if suffixes is None or file_path.suffix.lower() in suffixes:
            return CheckRecord(name, True, STATUS_OK, f"{name}あり", "")
    target = "対応する画像" if suffixes is not None else "ファイル"
    return CheckRecord(name, True, STATUS_NG, f"{target}が1つもない", fix)


# {
#   責務: [ run_checks: すべての確認項目を既定の順に実行して結果の一覧を返す ]
#   処理: [
#     1: Python・パッケージ・GPUを確認する
#     2: model_dir と image_dir が渡された時だけフォルダを確認する
#   ]
#   引数: [
#     model_dir: モデルフォルダ（None なら確認しない）
#     image_dir: 画像フォルダ（None なら確認しない）
#     find_spec: importlib.util.find_spec 相当（テストで差し替える）
#     python_version: sys.version_info 相当（テストで差し替える）
#     gpu_probe: GPU の取得関数（テストで差し替える）
#   ]
#   戻り値: [ CheckRecord の列 ]
# }
def run_checks(
    model_dir: Path | None = None,
    image_dir: Path | None = None,
    *,
    find_spec: Callable[[str], Any] = importlib.util.find_spec,
    python_version: tuple[int, ...] | None = None,
    gpu_probe: Callable[[], str | None] = probe_nvidia_smi,
) -> list[CheckRecord]:
    version = tuple(sys.version_info[:3]) if python_version is None else python_version
    records = [
        check_python(version),
        check_package("numpy", "numpy", True, 'pip install ".[dataset]"', find_spec),
        check_package("Pillow", "PIL", True, 'pip install ".[dataset]"', find_spec),
        check_package(
            "onnxruntime",
            "onnxruntime",
            False,
            '文字認識・タグ付けを使う時だけ pip install ".[tagger]"',
            find_spec,
        ),
        check_package(
            "torch",
            "torch",
            False,
            '方策勾配をGPUで行う時だけ pip install ".[train-gpu]"（cu126の入手は README）',
            find_spec,
        ),
        check_gpu(gpu_probe),
    ]
    if model_dir is not None:
        records.append(
            check_folder("モデルフォルダ", Path(model_dir), "設定のモデル配置先を確かめる")
        )
    if image_dir is not None:
        records.append(
            check_folder(
                "画像フォルダ",
                Path(image_dir),
                "画像を置くフォルダを指定し直す",
                suffixes=EXTENSIONS,
            )
        )
    return records
