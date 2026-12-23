"""保存容量のセクション（利用者向けの表示だけ）。

ファイルは削除・移動・書き換えしない。容量は image_drawer.storage の読み取り関数で数える。
画面にはファイル名・PID・内部の用語を出さず、design_storage_report.md の4行の言葉だけを使う。
教師データの保存先は利用者が入力欄で指定する。空の時は既定の保存先を決めず、途中経過は 0 B とする。
"""

from __future__ import annotations

import os
import tkinter as tk
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tkinter import filedialog, ttk

from image_drawer.storage.cli import _human_size
from image_drawer.storage.report import FAILED_FILE

# 画面の行の表示名（設計書の4つの言葉と同じ）
LABEL_WORKS = "作品と画像"
LABEL_MODELS = "モデル"
LABEL_PROGRESS = "教師データの途中経過"
LABEL_FAILED = "失敗した作業の記録"
# 表示の順番
STORAGE_LABELS: tuple[str, ...] = (LABEL_WORKS, LABEL_MODELS, LABEL_PROGRESS, LABEL_FAILED)
# 作品と画像として数えるフォルダ（リポジトリ直下からの相対パス）
WORKS_DIRS: tuple[str, ...] = ("data",)
# モデルとして数えるフォルダ（リポジトリ直下からの相対パス）
MODEL_DIRS: tuple[str, ...] = ("models", "checkpoints")
# 行の注記（操作の可否を平易に書く。ファイル名は書かない）
NOTES: dict[str, str] = {
    LABEL_WORKS: "ここでは消せません",
    LABEL_MODELS: "モデル画面で管理します",
    LABEL_PROGRESS: "消さないでください。消すと最初から計算し直しになります",
    LABEL_FAILED: "失敗の理由の記録です。消しても作り直せます",
}
# 教師データの保存先が未設定の時の注記
UNSET_NOTE = "教師データの保存先が未設定のため、0 B として扱います"
# 入力欄の見出し（利用者向けの言葉）
TEACHER_DIR_LABEL = "教師データの保存先"
# 保存先のフォルダが無い時の注記
MISSING_DIR_STATUS = "教師データの保存先のフォルダが見つかりません。0 B として数えました"
# 通常時の注記
COUNTED_STATUS = "容量を数えました。ファイルは消していません"
# 読み取れない場所があった時の注記（絶対パスなどの詳細は出さない）
INCOMPLETE_STATUS = "読み取れない場所があり、容量は不完全です"


@dataclass(frozen=True)
# {
#   責務: [ StorageRow: 画面の1行の表示内容を運ぶ ]
#   フィールド: [ label: 表示名, size_text: 容量の表示（例: 13.5 GB）, note: 操作の注記 ]
# }
class StorageRow:
    label: str
    size_text: str
    note: str


# {
#   責務: [ build_rows: 行ごとの容量から、画面に出す4行を作る（純粋関数） ]
#   処理: [ 1: STORAGE_LABELS の順に行を作る 2: 容量をバイトから表示用の文字にする 3: 教師データ未設定なら注記を足す ]
#   引数: [ usage: 表示名→バイト数の辞書, teacher_set: 教師データの保存先が設定済みか ]
#   戻り値: [ rows: StorageRow の一覧 ]
# }
def build_rows(usage: Mapping[str, int], teacher_set: bool = True) -> list[StorageRow]:
    rows: list[StorageRow] = []
    for label in STORAGE_LABELS:
        note = NOTES[label]
        if label == LABEL_PROGRESS and not teacher_set:
            note = UNSET_NOTE
        rows.append(StorageRow(label, _human_size(usage.get(label, 0)), note))
    return rows


# {
#   責務: [ total_bytes: 4行の容量の合計をバイトで返す（純粋関数） ]
#   処理: [ 1: STORAGE_LABELS の行だけを足す 2: 未知の表示名は数えない ]
#   引数: [ usage: 表示名→バイト数の辞書 ]
#   戻り値: [ total: 合計バイト ]
# }
def total_bytes(usage: Mapping[str, int]) -> int:
    return sum(int(usage.get(label, 0)) for label in STORAGE_LABELS)


# {
#   責務: [ total_text: 合計の1行表示を作る（例: 合計 13.5 GB） ]
#   処理: [ 1: total_bytes で合計を出す 2: 容量の表示にして「合計」を付ける ]
#   引数: [ usage: 表示名→バイト数の辞書 ]
#   戻り値: [ text: 合計の表示文字列 ]
# }
def total_text(usage: Mapping[str, int]) -> str:
    return f"合計 {_human_size(total_bytes(usage))}"


# {
#   責務: [ teacher_dir_from_text: 入力欄の文字から教師データの保存先を決める（純粋関数） ]
#   処理: [ 1: 前後の空白を取る 2: 空なら未設定（None）にする 3: 空でなければパスにする ]
#   引数: [ text: 入力欄の文字 ]
#   戻り値: [ path: 保存先のパス（未設定はNone） ]
# }
def teacher_dir_from_text(text: str) -> Path | None:
    cleaned = text.strip()
    if not cleaned:
        return None
    return Path(cleaned)


# {
#   責務: [ UsageReport: 1回の集計結果（容量・保存先の有無・読めない場所の有無）を運ぶ ]
#   フィールド: [ usage: 表示名→バイト数の辞書, teacher_exists: 保存先のフォルダが存在したか（未設定はNone）, incomplete: 読めない場所が1つでもあったか ]
# }
@dataclass(frozen=True)
class UsageReport:
    usage: dict[str, int]
    teacher_exists: bool | None
    incomplete: bool


# {
#   責務: [ _iter_files: フォルダ配下の通常ファイルを1件ずつ列挙する（読み取りのみ） ]
#   処理: [ 1: 存在しないフォルダは空として返す 2: os.walk を followlinks=False で回し、列挙の失敗を failures に集める 3: シンボリックリンクを除く 4: 実体パスを重複判定キーにして名前とサイズを返す ]
#   引数: [ root: 数えるフォルダ, failures: 読めなかった場所の記録（列挙の失敗とファイルの失敗を追記する） ]
#   戻り値: [ items: (重複判定キー, ファイル名, バイト数) の一覧 ]
#   副作用: [ failures に追記する ]
# }
def _iter_files(root: Path, failures: list[OSError]) -> list[tuple[str, str, int]]:
    items: list[tuple[str, str, int]] = []
    # 集計先が無いのは読み取りの失敗ではないため、記録しない
    if not root.exists():
        return items
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False, onerror=failures.append):
        for name in filenames:
            path = os.path.join(dirpath, name)
            # リンク先の容量を数えると別の場所を読んでしまうため、リンクは無視する
            if os.path.islink(path):
                continue
            try:
                size = os.path.getsize(path)
            except OSError as error:
                # 読めないファイルは容量に入らないため、不完全として記録する
                failures.append(error)
                continue
            # 実体パスで比べ、同じファイルの二重計上を防ぐ
            key = os.path.normcase(os.path.realpath(path))
            items.append((key, name, size))
    return items


# {
#   責務: [ collect_usage_report: 4行の容量を1回の観測で数え、保存先の状態と読取り失敗を返す（読み取りのみ） ]
#   処理: [ 1: 保存先の存在を1回だけ確かめる 2: 保存先を先に数え、失敗の記録と途中経過に分ける 3: 作品と画像・モデルは未計上のファイルだけを数える 4: 列挙の失敗があれば incomplete を立てる ]
#   引数: [ project_root: リポジトリ直下, teacher_out: 教師データの保存先（未設定はNone） ]
#   戻り値: [ report: UsageReport（usage・teacher_exists・incomplete） ]
#   副作用: [ なし（ファイルは読むが変更しない） ]
#   補足: [ 同じファイルは1回だけ数える。保存先が作品フォルダの中にある時は、保存先の分を途中経過として数え、作品と画像からは除く。途中経過の意味（保存先の合計から失敗の記録を引いた値）は従来どおり ]
# }
def collect_usage_report(project_root: Path, teacher_out: Path | None) -> UsageReport:
    usage: dict[str, int] = {LABEL_WORKS: 0, LABEL_MODELS: 0, LABEL_PROGRESS: 0, LABEL_FAILED: 0}
    failures: list[OSError] = []
    # 存在の観測は1回だけにし、状態行にも同じ結果を使う
    teacher_exists = None if teacher_out is None else teacher_out.is_dir()
    counted: set[str] = set()
    if teacher_exists:
        for key, name, size in _iter_files(teacher_out, failures):
            if key in counted:
                continue
            counted.add(key)
            if name == FAILED_FILE:
                usage[LABEL_FAILED] += size
            else:
                usage[LABEL_PROGRESS] += size
    for label, names in ((LABEL_WORKS, WORKS_DIRS), (LABEL_MODELS, MODEL_DIRS)):
        for name in names:
            for key, _file_name, size in _iter_files(project_root / name, failures):
                if key in counted:
                    continue
                counted.add(key)
                usage[label] += size
    return UsageReport(usage=usage, teacher_exists=teacher_exists, incomplete=bool(failures))


# {
#   責務: [ collect_usage: 4行の容量の辞書だけを返す（collect_usage_report の薄い包み） ]
#   処理: [ 1: collect_usage_report で数える 2: usage だけを返す ]
#   引数: [ project_root: リポジトリ直下, teacher_out: 教師データの保存先（未設定はNone） ]
#   戻り値: [ usage: 表示名→バイト数の辞書 ]
#   副作用: [ なし（ファイルは読むが変更しない） ]
# }
def collect_usage(project_root: Path, teacher_out: Path | None) -> dict[str, int]:
    return collect_usage_report(project_root, teacher_out).usage


# {
#   責務: [ status_text: 状態行の文字を、保存先の状態と読取り失敗から作る（純粋関数） ]
#   処理: [ 1: 保存先が無ければ「0 Bとして数えました」を入れる 2: 読めない場所があれば不完全の注記を入れる 3: 何も無ければ通常の注記を返す ]
#   引数: [ report: collect_usage_report の結果 ]
#   戻り値: [ text: 状態行の文字 ]
# }
def status_text(report: UsageReport) -> str:
    parts: list[str] = []
    if report.teacher_exists is False:
        parts.append(MISSING_DIR_STATUS)
    if report.incomplete:
        parts.append(INCOMPLETE_STATUS)
    return " / ".join(parts) if parts else COUNTED_STATUS


# {
#   責務: [ StoragePanel: 保存容量の4行と合計を表示し、教師データの保存先を入力して、更新ボタンで数え直すTkの枠 ]
#   フィールド: [ rows: 行ごとの値を表示するラベル, total: 合計のラベル, status: 最後の更新結果の注記, teacher_var: 保存先の入力欄の文字 ]
# }
class StoragePanel(ttk.Frame):
    # {
    #   責務: [ __init__: 画面の部品を作り、保存先を受け取る ]
    #   処理: [ 1: 保存先の入力欄と参照ボタンを作る 2: 4行と合計の部品を作る 3: 更新ボタンを置く 4: 保存先の初期値を入力欄へ入れる ]
    #   引数: [ master: 親の部品, project_root: リポジトリ直下（省略時はこのパッケージの親）, teacher_out: 教師データの保存先の初期値（省略時は未設定） ]
    #   戻り値: [ なし ]
    #   副作用: [ 部品を作る。フォルダは読まない（更新ボタンを押した時だけ読む） ]
    # }
    def __init__(
        self,
        master: tk.Misc,
        project_root: Path | None = None,
        teacher_out: Path | None = None,
    ) -> None:
        super().__init__(master)
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        ttk.Label(self, text="保存容量", font=("", 11, "bold")).pack(anchor="w")
        # 教師データの保存先の入力欄（空の時は0 Bとして扱い、既定の保存先は決めない）
        self.teacher_var = tk.StringVar(
            master=self, value="" if teacher_out is None else str(teacher_out)
        )
        dir_row = ttk.Frame(self)
        dir_row.pack(fill="x", pady=(4, 2))
        ttk.Label(dir_row, text=TEACHER_DIR_LABEL, width=20).pack(side="left")
        ttk.Entry(dir_row, textvariable=self.teacher_var, width=40).pack(side="left")
        ttk.Button(dir_row, text="参照...", command=self.choose_teacher_dir).pack(side="left")
        self.labels: dict[str, tuple[ttk.Label, ttk.Label]] = {}
        for label in STORAGE_LABELS:
            row = ttk.Frame(self)
            row.pack(fill="x", pady=2)
            ttk.Label(row, text=label, width=20).pack(side="left")
            size = ttk.Label(row, text="-", width=12)
            size.pack(side="left")
            note = ttk.Label(row, text="")
            note.pack(side="left")
            self.labels[label] = (size, note)
        self.total = ttk.Label(self, text="合計 -")
        self.total.pack(anchor="w", pady=(4, 0))
        self.status = ttk.Label(self, text="「更新」で容量を数えます")
        self.status.pack(anchor="w")
        ttk.Button(self, text="更新", command=self.refresh).pack(anchor="w", pady=(4, 0))

    # {
    #   責務: [ teacher_dir: 入力欄から今の教師データの保存先を返す（相対パスはproject_root基準） ]
    #   処理: [ 1: 入力欄の文字を teacher_dir_from_text でパスにする 2: 未設定ならNoneを返す 3: 絶対パスはそのまま返す 4: 相対パスはproject_rootに結合する（cwdは使わない） ]
    #   引数: [ なし ]
    #   戻り値: [ path: 保存先のパス（未設定はNone） ]
    #   副作用: [ なし ]
    # }
    def teacher_dir(self) -> Path | None:
        path = teacher_dir_from_text(self.teacher_var.get())
        if path is None or path.is_absolute():
            return path
        return self.project_root / path

    # {
    #   責務: [ choose_teacher_dir: フォルダ選択の画面で保存先を選び、入力欄へ入れる ]
    #   処理: [ 1: 標準のフォルダ選択を開く 2: 選ばれた時だけ入力欄を書き換える ]
    #   引数: [ なし ]
    #   戻り値: [ なし ]
    #   副作用: [ 入力欄の文字を変える。ファイルは変更しない ]
    #   補足: [ 取り消しの時は何もしない ]
    # }
    def choose_teacher_dir(self) -> None:
        chosen = filedialog.askdirectory(parent=self)
        if chosen:
            self.teacher_var.set(chosen)

    # {
    #   責務: [ refresh: 容量を数え直して画面の値を書き換える ]
    #   処理: [ 1: 入力欄の保存先で collect_usage_report により1回の観測で数える 2: build_rows で行の文字を作る 3: 行と合計を書き換える 4: status_text で状態行を書く ]
    #   引数: [ なし ]
    #   戻り値: [ なし ]
    #   副作用: [ 画面の表示を変える。ファイルは変更しない ]
    # }
    def refresh(self) -> None:
        teacher = self.teacher_dir()
        report = collect_usage_report(self.project_root, teacher)
        for row in build_rows(report.usage, teacher_set=teacher is not None):
            size, note = self.labels[row.label]
            size.config(text=row.size_text)
            note.config(text=row.note)
        self.total.config(text=total_text(report.usage))
        self.status.config(text=status_text(report))
