"""GUIの利用者設定を、利用者が選んだ1つのJSONファイルへ書き出し、読み込んで検証する。

書き出すのは設定ファイル（既定は data/gui_settings.json）の中の、秘密らしくない項目だけ。
秘密らしいキー（token・password・api_key を名前に含むもの）は書き出さず、読み込み時も捨てる。
書き出し先の既存ファイルは上書きしない。
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from contextlib import suppress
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
#   処理: [ 1: 秘密らしい名前の項目を除く 2: 値が単純な型（文字列・数・真偽・null）の項目だけ残す 3: 非有限の小数（NaN・無限大）を除く ]
#   引数: [ settings: 元の設定の辞書 ]
#   戻り値: [ filtered: 書き出す設定の辞書 ]
#   補足: [ 入れ子の値は持ち出さない。除外した項目名は戻り値に含めない ]
# }
def filter_settings(settings: dict) -> dict:
    filtered: dict = {}
    for key, value in settings.items():
        if not isinstance(key, str) or is_secret_key(key):
            continue
        if not isinstance(value, _SCALAR_TYPES):
            continue
        if isinstance(value, float) and not math.isfinite(value):
            continue
        filtered[key] = value
    return filtered


# {
#   責務: [ _encode_document: 書き出す設定を、ファイルに書くバイト列にする ]
#   処理: [ 1: 形式名と版を付けて標準のJSONにする 2: UTF-8へ符号化する 3: 読み込みと同じ上限を超えれば拒否する ]
#   引数: [ settings: 絞り込み済みの設定の辞書 ]
#   戻り値: [ data: 書き出すUTF-8のバイト列 ]
#   エラー: [ 符号化できない文字（対にならないサロゲートなど）、上限超過は SettingsExportError ]
# }
def _encode_document(settings: dict) -> bytes:
    document = {"format": FORMAT_NAME, "version": FORMAT_VERSION, "settings": settings}
    try:
        text = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
        data = (text + "\n").encode("utf-8")
    except ValueError as error:
        raise SettingsExportError("設定を書き出せる形にできません") from error
    if len(data) > _MAX_FILE_BYTES:
        raise SettingsExportError("設定が大きすぎて書き出せません")
    return data


# {
#   責務: [ _publish_new_file: 一時ファイルの内容を、既存を上書きせずに出力先として公開する ]
#   処理: [ 1: ハードリンクで出力先を作る 2: ハードリンクが使えなければ排他作成で同じ内容を書く 3: 書き込みに失敗したら自分が作った出力先を消す ]
#   引数: [ temporary: 書き込み済みの一時ファイル, destination: 出力先, data: 一時ファイルと同じ内容 ]
#   戻り値: []
#   副作用: [ destination を新規作成する ]
#   エラー: [ 出力先が既にあれば FileExistsError、書けなければ OSError ]
# }
def _publish_new_file(temporary: Path, destination: Path, data: bytes) -> None:
    try:
        os.link(temporary, destination)
        return
    except FileExistsError:
        raise
    except OSError:
        # FAT32・exFATや一部の共有フォルダはハードリンクを作れない
        pass
    stream = open(destination, "xb")
    try:
        with stream:
            stream.write(data)
    except OSError:
        with suppress(OSError):
            destination.unlink()
        raise


# {
#   責務: [ export_settings: 設定ファイルの内容を、利用者が選んだ1つのJSONファイルへ書き出す ]
#   処理: [ 1: 出力先が既にあれば拒否する 2: 元の設定を読み秘密らしい項目を除いて直列化する 3: 呼び出しごとの一時ファイルへ書く 4: 既存を上書きせずに公開し、一時ファイルを消す ]
#   引数: [ source: 設定ファイル（例: data/gui_settings.json）, destination: 書き出し先のJSONファイル ]
#   戻り値: [ count: 書き出した項目の数 ]
#   副作用: [ destination を新規作成する。親フォルダが無ければ作る ]
#   エラー: [ 出力先が既存、元が壊れている、上限超過、符号化や書き込みの失敗は SettingsExportError ]
# }
def export_settings(source: Path, destination: Path) -> int:
    if destination.exists():
        raise SettingsExportError("出力先が既にあるため上書きしません")
    settings = filter_settings(_read_source_settings(source))
    data = _encode_document(settings)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(
            dir=destination.parent, prefix=".settings-export-", suffix=".tmp"
        )
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(data)
            try:
                _publish_new_file(temporary, destination, data)
            except FileExistsError as error:
                raise SettingsExportError("出力先が既にあるため上書きしません") from error
        finally:
            with suppress(OSError):
                temporary.unlink()
    except OSError as error:
        raise SettingsExportError("出力先へ書けません") from error
    return len(settings)


# {
#   責務: [ import_settings: 書き出したJSONファイルを読み、検証して設定の辞書を返す ]
#   処理: [ 1: 上限+1バイトまでだけ読み、超えれば拒否する 2: UTF-8のJSONと形式名・整数の版を確かめる 3: 設定の項目を検証し、秘密らしい項目と単純でない値と非有限の小数を捨てる ]
#   引数: [ source: 書き出したJSONファイル ]
#   戻り値: [ settings: 検証済みの設定の辞書 ]
#   エラー: [ 読めない・大きすぎる・UTF-8でない・壊れたJSON・形式や版の違い・項目が辞書でない時は SettingsExportError ]
#   補足: [ 呼び出し側が設定ファイルへ反映する。この関数は設定ファイルを書き換えない ]
# }
def import_settings(source: Path) -> dict:
    try:
        with open(source, "rb") as stream:
            data = stream.read(_MAX_FILE_BYTES + 1)
    except OSError as error:
        raise SettingsExportError("設定ファイルを読めません") from error
    if len(data) > _MAX_FILE_BYTES:
        raise SettingsExportError("ファイルが大きすぎます")
    try:
        text = data.decode("utf-8")
    except UnicodeError as error:
        raise SettingsExportError("設定ファイルがUTF-8ではありません") from error
    try:
        document = json.loads(text)
    except (ValueError, RecursionError) as error:
        raise SettingsExportError("設定ファイルのJSONが壊れています") from error
    if not isinstance(document, dict):
        raise SettingsExportError("設定ファイルの形式が正しくありません")
    version = document.get("version")
    # type で比べ、true や 1.0 が 1 と等しいと扱われるのを避ける
    if (
        document.get("format") != FORMAT_NAME
        or type(version) is not int
        or version != FORMAT_VERSION
    ):
        raise SettingsExportError("対応していない設定ファイルの形式または版です")
    settings = document.get("settings")
    if not isinstance(settings, dict):
        raise SettingsExportError("settings の項目が辞書ではありません")
    return filter_settings(settings)
