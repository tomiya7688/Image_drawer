"""GUIが次回の起動まで覚えておく利用者の設定を読み書きする。

保存するのは教師データの保存先だけ。置き場所はGit管理外の data/ の中。
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

SETTINGS_PATH = Path(__file__).resolve().parents[2] / "data" / "gui_settings.json"
TEACHER_OUT_KEY = "teacher_out"


# {
#   責務: [ load_teacher_out: 覚えている教師データの保存先を読む ]
#   処理: [ 1: 設定ファイルをJSONとして読む 2: 絶対パスの文字列が入っている時だけパスにする ]
#   引数: [ settings_path: 設定ファイル ]
#   戻り値: [ path: 保存先。無い・読めない・壊れている時はNone ]
#   補足: [ 起動を止めないため例外は出さない。相対パスは別の場所を指しうるので使わない ]
# }
def load_teacher_out(settings_path: Path) -> Path | None:
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    value = data.get(TEACHER_OUT_KEY) if isinstance(data, dict) else None
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else None


# {
#   責務: [ save_teacher_out: 教師データの保存先を次回の起動のために覚える ]
#   処理: [ 1: 保存先を絶対パスにする 2: 別名のファイルへ書いてから置き換える ]
#   引数: [ settings_path: 設定ファイル, teacher_out: 保存先 ]
#   戻り値: [ なし ]
#   副作用: [ 設定ファイルを書き換える ]
#   エラー: [ 書けない時はログに1行残すだけで、例外は出さない ]
# }
def save_teacher_out(settings_path: Path, teacher_out: Path) -> None:
    temporary = settings_path.with_name(settings_path.name + ".tmp")
    try:
        text = json.dumps({TEACHER_OUT_KEY: str(teacher_out.resolve())})
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, settings_path)
    except (OSError, ValueError) as error:
        logging.getLogger(__name__).warning("設定を保存できません: %s", type(error).__name__)
