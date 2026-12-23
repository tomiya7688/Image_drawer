"""GUIが次回の起動まで覚えておく利用者の設定を読み書きする。

保存するのは教師データの保存先と、最後に選んだ一覧ファイルのパス。置き場所はGit管理外の data/ の中。
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

SETTINGS_PATH = Path(__file__).resolve().parents[2] / "data" / "gui_settings.json"
TEACHER_OUT_KEY = "teacher_out"
TEACHER_LIST_KEY = "teacher_list"


# {
#   責務: [ _read_settings: 設定ファイルの内容を辞書で読む ]
#   処理: [ 1: 設定ファイルをJSONとして読む 2: 辞書でなければ空にする ]
#   引数: [ settings_path: 設定ファイル ]
#   戻り値: [ data: 設定の辞書。無い・読めない・壊れている時は空の辞書 ]
#   補足: [ 起動を止めないため例外は出さない ]
# }
def _read_settings(settings_path: Path) -> dict:
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


# {
#   責務: [ _load_path: 設定の1項目を絶対パスとして読む ]
#   処理: [ 1: 設定を読む 2: 絶対パスの文字列が入っている時だけパスにする ]
#   引数: [ settings_path: 設定ファイル, key: 項目名 ]
#   戻り値: [ path: パス。無い・読めない・壊れている時はNone ]
#   補足: [ 相対パスは別の場所を指しうるので使わない ]
# }
def _load_path(settings_path: Path, key: str) -> Path | None:
    value = _read_settings(settings_path).get(key)
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else None


# {
#   責務: [ _save_path: 設定の1項目を絶対パスで書き、他の項目は残す ]
#   処理: [ 1: 今の設定を読む 2: 1項目を絶対パスにして差し替える 3: 別名のファイルへ書いてから置き換える ]
#   引数: [ settings_path: 設定ファイル, key: 項目名, value: 覚えるパス ]
#   戻り値: [ なし ]
#   副作用: [ 設定ファイルを書き換える ]
#   エラー: [ 書けない時はログに1行残すだけで、例外は出さない ]
# }
def _save_path(settings_path: Path, key: str, value: Path) -> None:
    temporary = settings_path.with_name(settings_path.name + ".tmp")
    try:
        data = _read_settings(settings_path)
        data[key] = str(value.resolve())
        text = json.dumps(data)
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, settings_path)
    except (OSError, ValueError, RecursionError) as error:
        logging.getLogger(__name__).warning("設定を保存できません: %s", type(error).__name__)


# {
#   責務: [ load_teacher_out: 覚えている教師データの保存先を読む ]
#   処理: [ 1: _load_path で保存先の項目を読む ]
#   引数: [ settings_path: 設定ファイル ]
#   戻り値: [ path: 保存先。無い・読めない・壊れている時はNone ]
# }
def load_teacher_out(settings_path: Path) -> Path | None:
    return _load_path(settings_path, TEACHER_OUT_KEY)


# {
#   責務: [ save_teacher_out: 教師データの保存先を次回の起動のために覚える ]
#   処理: [ 1: _save_path で保存先の項目だけを書き換える ]
#   引数: [ settings_path: 設定ファイル, teacher_out: 保存先 ]
#   戻り値: [ なし ]
#   副作用: [ 設定ファイルを書き換える ]
#   エラー: [ 書けない時はログに1行残すだけで、例外は出さない ]
# }
def save_teacher_out(settings_path: Path, teacher_out: Path) -> None:
    _save_path(settings_path, TEACHER_OUT_KEY, teacher_out)


# {
#   責務: [ load_teacher_list: 覚えている、最後に選んだ一覧ファイルのパスを読む ]
#   処理: [ 1: _load_path で一覧の項目を読む ]
#   引数: [ settings_path: 設定ファイル ]
#   戻り値: [ path: 一覧ファイル。無い・読めない・壊れている時はNone ]
# }
def load_teacher_list(settings_path: Path) -> Path | None:
    return _load_path(settings_path, TEACHER_LIST_KEY)


# {
#   責務: [ save_teacher_list: 最後に選んだ一覧ファイルのパスを次回の起動のために覚える ]
#   処理: [ 1: _save_path で一覧の項目だけを書き換える ]
#   引数: [ settings_path: 設定ファイル, teacher_list: 一覧ファイル ]
#   戻り値: [ なし ]
#   副作用: [ 設定ファイルを書き換える ]
#   エラー: [ 書けない時はログに1行残すだけで、例外は出さない ]
# }
def save_teacher_list(settings_path: Path, teacher_list: Path) -> None:
    _save_path(settings_path, TEACHER_LIST_KEY, teacher_list)
