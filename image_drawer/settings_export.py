"""GUIの利用者設定を、利用者が選んだ1つのJSONファイルへ書き出し、読み込んで検証する。

書き出すのは設定ファイル（既定は data/gui_settings.json）の中の、秘密らしくない項目だけ。
秘密らしいキー（token・password・api_key を名前に含むもの）は書き出さず、読み込み時も捨てる。
書き出し先の既存ファイルは上書きしない。
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

FORMAT_NAME = "image_drawer_settings"
FORMAT_VERSION = 1
_SECRET_KEY_PATTERN = re.compile(r"token|password|api[_-]?key", re.IGNORECASE)
_SCALAR_TYPES = (str, int, float, bool, type(None))
_MAX_FILE_BYTES = 1024 * 1024


# {
#   責務: [ SettingsExportError: 設定の書き出し・読み込みで扱えない時の例外を表す ]
#   フィールド: [ なし（メッセージだけを持つ ValueError の派生） ]
#   補足: [ 利用者に見せる日本語の理由をメッセージに入れる ]
# }
class SettingsExportError(ValueError):
    """書き出し・読み込みで設定ファイルとして扱えない時に上げる例外。"""


# {
#   責務: [ is_secret_key: 項目名が秘密らしい名前かを判定する ]
#   処理: [ 1: token・password・api_key（大文字小文字、_と-の違いを除く）を名前に含むかを調べる ]
#   引数: [ key: 項目名 ]
#   戻り値: [ secret: 秘密らしい名前ならTrue ]
#   補足: [ 名前で判定する。値の中身は見ない ]
# }
def is_secret_key(key: str) -> bool:
    return _SECRET_KEY_PATTERN.search(key) is not None


# {
#   責務: [ _read_source_settings: 書き出し元の設定ファイルを辞書で読む ]
#   処理: [ 1: 無ければ空の辞書を返す 2: JSONとして読み、辞書でなければ拒否する ]
#   引数: [ source: 設定ファイルのパス ]
#   戻り値: [ data: 設定の辞書 ]
#   エラー: [ 壊れたJSONや辞書でない内容は SettingsExportError ]
# }
def _read_source_settings(source: Path) -> dict:
    if not source.exists():
        return {}
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as error:
        raise SettingsExportError("設定ファイルを読めません") from error
    if not isinstance(data, dict):
        raise SettingsExportError("設定ファイルの中身が辞書ではありません")
    return data


# {
#   責務: [ filter_settings: 書き出してよい項目だけを残す ]
#   処理: [ 1: 秘密らしい名前の項目を除く 2: 値が単純な型（文字列・数・真偽・null）の項目だけ残す ]
#   引数: [ settings: 元の設定の辞書 ]
#   戻り値: [ filtered: 書き出す設定の辞書 ]
#   補足: [ 入れ子の値は持ち出さない。除外した項目名は戻り値に含めない ]
# }
def filter_settings(settings: dict) -> dict:
    filtered: dict = {}
    for key, value in settings.items():
        if not isinstance(key, str) or is_secret_key(key):
            continue
        if isinstance(value, _SCALAR_TYPES):
            filtered[key] = value
    return filtered


# {
#   責務: [ export_settings: 設定ファイルの内容を、利用者が選んだ1つのJSONファイルへ書き出す ]
#   処理: [ 1: 出力先が既にあれば拒否する 2: 元の設定を読み秘密らしい項目を除く 3: 形式名と版を付けて一時ファイルへ書き、置き換える ]
#   引数: [ source: 設定ファイル（例: data/gui_settings.json）, destination: 書き出し先のJSONファイル ]
#   戻り値: [ count: 書き出した項目の数 ]
#   副作用: [ destination を新規作成する ]
#   エラー: [ 出力先が既存、元が壊れている、書けない時は SettingsExportError ]
# }
def export_settings(source: Path, destination: Path) -> int:
    if destination.exists():
        raise SettingsExportError("出力先が既にあるため上書きしません")
    settings = filter_settings(_read_source_settings(source))
    document = {"format": FORMAT_NAME, "version": FORMAT_VERSION, "settings": settings}
    text = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, destination)
    except OSError as error:
        raise SettingsExportError("出力先へ書けません") from error
    return len(settings)


# {
#   責務: [ import_settings: 書き出したJSONファイルを読み、検証して設定の辞書を返す ]
#   処理: [ 1: サイズ上限内で読む 2: JSONと形式名・版を確かめる 3: 設定の項目を検証し、秘密らしい項目と単純でない値を捨てる ]
#   引数: [ source: 書き出したJSONファイル ]
#   戻り値: [ settings: 検証済みの設定の辞書 ]
#   エラー: [ 読めない・壊れたJSON・形式や版の違い・項目が辞書でない時は SettingsExportError ]
#   補足: [ 呼び出し側が設定ファイルへ反映する。この関数は設定ファイルを書き換えない ]
# }
def import_settings(source: Path) -> dict:
    try:
        size = source.stat().st_size
        text = source.read_text(encoding="utf-8") if size <= _MAX_FILE_BYTES else None
    except OSError as error:
        raise SettingsExportError("設定ファイルを読めません") from error
    if text is None:
        raise SettingsExportError("ファイルが大きすぎます")
    try:
        document = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise SettingsExportError("設定ファイルのJSONが壊れています") from error
    if not isinstance(document, dict):
        raise SettingsExportError("設定ファイルの形式が正しくありません")
    version = document.get("version")
    if (
        document.get("format") != FORMAT_NAME
        or isinstance(version, bool)
        or version != FORMAT_VERSION
    ):
        raise SettingsExportError("対応していない設定ファイルの形式または版です")
    settings = document.get("settings")
    if not isinstance(settings, dict):
        raise SettingsExportError("settings の項目が辞書ではありません")
    return filter_settings(settings)
