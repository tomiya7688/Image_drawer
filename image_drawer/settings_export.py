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
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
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
#   責務: [ _file_identity: ファイルの識別情報（デバイス番号と inode 相当）を作る。取れない時は None ]
#   処理: [ 1: st_ino が0（識別不能な環境）なら None を返す 2: st_dev と st_ino の組を返す ]
#   引数: [ info: os.stat または os.fstat の結果 ]
#   戻り値: [ identity: (st_dev, st_ino) の組、識別できなければ None ]
#   副作用: [ なし ]
#   エラー: [ なし ]
# }
def _file_identity(info: os.stat_result) -> tuple[int, int] | None:
    if info.st_ino == 0:
        return None
    return (info.st_dev, info.st_ino)


# {
#   責務: [ _remove_own_file: 書き込みに失敗した出力先が、自分が作ったファイルの時だけ消す ]
#   処理: [ 1: 識別情報が無ければ消さず例外にする 2: os.stat で今の識別情報を取り、開いた時点と一致するか比べる 3: 一致しても、今の内容が自分の書こうとした内容の先頭部分と一致するか比べる 4: 両方一致した時だけ unlink する 5: どれかが一致しなければ消さず例外にする ]
#   引数: [ destination: 出力先, identity: 排他作成で開いた時点の識別情報（None可）, data: 書こうとした内容, cause: 元の書き込み失敗 ]
#   戻り値: []
#   副作用: [ 条件が揃った時だけ destination を削除する ]
#   エラー: [ 識別できない、または別のファイルに変わっていた時は SettingsExportError（理由を含む） ]
#   補足: [ Linuxではファイルを消した直後に同じinode番号が再利用されうるため、識別情報だけでは別の書き手のファイルを区別できない。内容の先頭一致を併せて確かめる ]
# }
def _remove_own_file(
    destination: Path, identity: tuple[int, int] | None, data: bytes, cause: OSError
) -> None:
    if identity is None:
        raise SettingsExportError(
            "出力先を自分が作ったファイルと確かめられないため消しません"
        ) from cause
    try:
        info = os.stat(destination)
        current = _file_identity(info)
        # 内容は書こうとした内容の先頭部分だけを許す（別の書き手の内容なら一致しない）
        content = destination.read_bytes() if current == identity else None
    except OSError:
        content = None
    if content is None or len(content) > len(data) or not data.startswith(content):
        raise SettingsExportError(
            "書き込み失敗後に出力先が別のファイルへ変わっていたため消しません"
        ) from cause
    with suppress(OSError):
        destination.unlink()


# {
#   責務: [ _publish_new_file: 一時ファイルの内容を、既存を上書きせずに出力先として公開する ]
#   処理: [ 1: ハードリンクで出力先を作る 2: ハードリンクが使えなければ排他作成で同じ内容を書く 3: 書き込みに失敗したら、開いた時の識別情報と内容が一致する時だけ自分が作った出力先を消す ]
#   引数: [ temporary: 書き込み済みの一時ファイル, destination: 出力先, data: 一時ファイルと同じ内容 ]
#   戻り値: []
#   副作用: [ destination を新規作成する。書き込み失敗時は自分のファイルだけ消す ]
#   エラー: [ 出力先が既にあれば FileExistsError、書けなければ OSError。別のファイルに変わっていた時は SettingsExportError ]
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
    identity: tuple[int, int] | None = None
    try:
        with stream:
            # 排他作成で開いた時点の識別情報を記録する（後片付けで自分のファイルか確かめる）
            identity = _file_identity(os.fstat(stream.fileno()))
            stream.write(data)
    except OSError as error:
        _remove_own_file(destination, identity, data, error)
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
