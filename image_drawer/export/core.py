"""生成物と利用者設定を指定フォルダへ書き出す純粋な処理。

GUIには依存しない。既存ファイルは上書きせず、シンボリックリンクは追従しない。
"""

import hashlib
import json
import os
import stat
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any, BinaryIO

# 書き出す画像の拡張子（小文字で比べる）
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})
# 設定の中で秘密として除くキーの一部（小文字で比べる）
SECRET_KEY_PARTS = ("token", "key", "password", "passwd", "secret", "credential")
# 書き出す設定ファイルの名前
SETTINGS_NAME = "settings.json"
# 書き出しの一覧ファイルの名前
MANIFEST_NAME = "manifest.json"
# ハッシュ計算と複写の1回で読む大きさ（バイト）
CHUNK_SIZE = 1024 * 1024
# Windows の再解析点（ジャンクション等）を示すファイル属性ビット
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
# Path.is_junction() は Python 3.12 以降にだけあるため、版で判定方法を切り替える
_HAS_IS_JUNCTION = sys.version_info >= (3, 12)


# {
#   責務: [ SourceSkipped: 元画像を安全に読めないため書き出さないことを知らせる例外 ]
#   フィールド: [ なし。メッセージに飛ばした理由を入れる ]
#   補足: [ export_outputs の中で捕まえ、マニフェストの skipped に理由を記録する ]
# }
class SourceSkipped(Exception):
    pass


# {
#   責務: [ sanitize_settings: 設定から秘密らしいキーとその値を取り除く ]
#   処理: [ 1: 辞書のキーを小文字にして秘密の部分文字列と照合する 2: 一致したキーは値ごと除く 3: 残りの値は辞書・リスト・タプルを再帰的に処理する（タプルは タプルのまま返す） ]
#   引数: [ settings: 利用者の設定（JSONにできる値） ]
#   戻り値: [ clean: 秘密を除いた新しい設定。元の値は変えない ]
#   補足: [ キー名だけで判定する。値の中身は見ない。タプルの中の辞書にある秘密キーも除く ]
# }
def sanitize_settings(settings: Any) -> Any:
    if isinstance(settings, dict):
        clean: dict[str, Any] = {}
        for key, value in settings.items():
            # 秘密らしいキーは値ごと書き出さない
            if _is_secret_key(str(key)):
                continue
            clean[key] = sanitize_settings(value)
        return clean
    if isinstance(settings, list):
        return [sanitize_settings(item) for item in settings]
    if isinstance(settings, tuple):
        # タプルの中の辞書も秘密を除くため、要素ごとに再帰処理してタプルに戻す
        return tuple(sanitize_settings(item) for item in settings)
    return settings


# {
#   責務: [ _is_secret_key: キー名が秘密を示すかを返す ]
#   処理: [ 1: キー名を小文字にする 2: SECRET_KEY_PARTS のどれかを含むかを調べる ]
#   引数: [ key: キー名 ]
#   戻り値: [ secret: 秘密らしければTrue ]
# }
def _is_secret_key(key: str) -> bool:
    lowered = key.lower()
    return any(part in lowered for part in SECRET_KEY_PARTS)


# {
#   責務: [ sha256_file: ファイルのSHA-256を16進文字列で返す ]
#   処理: [ 1: ファイルを小さく分けて読む 2: 読んだ分をハッシュに足す ]
#   引数: [ path: 計算するファイル ]
#   戻り値: [ digest: 64文字の16進文字列 ]
# }
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


# {
#   責務: [ _list_images: 元フォルダ直下から書き出す画像の候補を列挙する ]
#   処理: [ 1: os.scandir で直下だけを見る 2: シンボリックリンク・通常でないもの・画像でないものを飛ばす 3: names があれば名前で絞る ]
#   引数: [ src: 元フォルダ, names: 書き出す名前の集合（Noneなら全部） ]
#   戻り値: [ paths: 書き出す画像のパスを名前順に並べた一覧 ]
#   補足: [ 名前が指定されていて存在しないものは ValueError にする ]
# }
def _list_images(src: Path, names: set[str] | None) -> list[Path]:
    found: dict[str, Path] = {}
    with os.scandir(src) as entries:
        for entry in entries:
            # リンク先を読むと別の場所を書き出すため、リンクは飛ばす
            if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                continue
            if Path(entry.name).suffix.lower() not in IMAGE_SUFFIXES:
                continue
            found[entry.name] = Path(entry.path)
    if names is None:
        return [found[name] for name in sorted(found)]
    missing = sorted(names - found.keys())
    if missing:
        raise ValueError(f"指定された画像が元フォルダにありません: {missing}")
    return [found[name] for name in sorted(names)]


# {
#   責務: [ _split_case_collisions: 大文字小文字だけが違う同名の画像を、先に並んだ1件だけ残して分ける ]
#   処理: [ 1: 名前を casefold した鍵で既出を覚える 2: 既出と衝突した後の1件は残さず理由を記録する 3: 残りを順番どおりに返す ]
#   引数: [ images: 書き出す候補のパス一覧（名前順） ]
#   戻り値: [ kept: 書き出す候補の一覧, skipped: name と reason を持つ辞書の一覧 ]
#   補足: [ Windows は大文字小文字を区別せず同じファイルとして扱うため、どの環境でも衝突として扱い、上書きや途中失敗を防ぐ ]
# }
def _split_case_collisions(images: list[Path]) -> tuple[list[Path], list[dict[str, str]]]:
    first_by_key: dict[str, str] = {}
    kept: list[Path] = []
    skipped: list[dict[str, str]] = []
    for image in images:
        key = image.name.casefold()
        if key in first_by_key:
            skipped.append(
                {
                    "name": image.name,
                    "reason": (
                        f"大文字小文字だけが違う {first_by_key[key]} と同じ名前になるため書き出しません"
                    ),
                }
            )
            continue
        first_by_key[key] = image.name
        kept.append(image)
    return kept, skipped


# {
#   責務: [ _lstat_source: 元パスの現在の状態をリンクをたどらずに取る ]
#   処理: [ 1: os.lstat で元パスを調べる ]
#   引数: [ path: 元ファイルのパス ]
#   戻り値: [ st: os.lstat の結果 ]
#   エラー: [ 取得できなければ OSError ]
#   補足: [ 差し替えの検出を試験で再現できるよう、呼び出しを1か所にまとめている ]
# }
def _lstat_source(path: Path) -> os.stat_result:
    return os.lstat(path)


# {
#   責務: [ _open_source_checked: 元画像を、開いた実体がパスの指す通常ファイルと同じ場合だけ開く ]
#   処理: [ 1: 開く前に lstat でパスを調べ、リンク・通常ファイル以外なら開かず飛ばす 2: 列挙時の実体（expected）があれば dev・ino が一致するか比べ、違えば飛ばす 3: 対応する環境では O_NOFOLLOW と O_NONBLOCK を付けて開く（FIFOでもブロックしない） 4: fstat で開いた実体、lstat でパスの現在の状態を取る 5: パスがリンク、開いた実体が通常ファイルでない、または dev・ino が違えば閉じて飛ばす 6: 一致すれば読み込み用のファイルを返す ]
#   引数: [ src: 元画像のパス, expected: 列挙時に取った lstat の結果（不明なら None） ]
#   戻り値: [ handle: 開いたバイナリファイル（呼び出し側が閉じる） ]
#   エラー: [ 開けない・検査で不一致なら SourceSkipped（理由を含む） ]
#   補足: [ Windows には O_NOFOLLOW・O_NONBLOCK が無いため、開く前の lstat で FIFO 等を飛ばし、開いた後に fd と lstat を比べて差し替えを検出する。fd は最初に開いた実体を指すので、後から差し替わっても別の場所は読まない。st_ino が0を返すファイルシステムでは dev・ino の比較が効かない ]
# }
def _open_source_checked(src: Path, expected: os.stat_result | None = None) -> BinaryIO:
    # 開く前に、リンク・通常ファイル以外（FIFO等）へ変わっていれば、ブロックする前に飛ばす
    try:
        before = _lstat_source(src)
    except OSError as error:
        raise SourceSkipped(
            f"確認できないため飛ばしました: {src.name} ({error.strerror})"
        ) from error
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise SourceSkipped(f"開く前に別のものへ変わっていたため飛ばしました: {src.name}")
    # 列挙時の実体と違えば、列挙後に別のファイルへ置き換えられたとみなして飛ばす
    if expected is not None and (before.st_dev, before.st_ino) != (
        expected.st_dev,
        expected.st_ino,
    ):
        raise SourceSkipped(f"列挙後に別のものへ変わったため飛ばしました: {src.name}")
    # O_NONBLOCK は書き手のいない FIFO でも open が止まらないようにする（Windows には無いので 0）
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(src, flags)
    except OSError as error:
        raise SourceSkipped(f"開けないため飛ばしました: {src.name} ({error.strerror})") from error
    # 通常ファイルか確かめてから fdopen する。ディレクトリ等は fdopen 前に飛ばし、fd を閉じる
    try:
        opened = os.fstat(fd)
        current = _lstat_source(src)
    except OSError as error:
        os.close(fd)
        raise SourceSkipped(
            f"確認できないため飛ばしました: {src.name} ({error.strerror})"
        ) from error
    same_object = (opened.st_dev, opened.st_ino) == (current.st_dev, current.st_ino)
    if stat.S_ISLNK(current.st_mode) or not stat.S_ISREG(opened.st_mode) or not same_object:
        os.close(fd)
        raise SourceSkipped(f"開いた後に別のものへ変わったため飛ばしました: {src.name}")
    try:
        return os.fdopen(fd, "rb")
    except OSError as error:
        os.close(fd)
        raise SourceSkipped(
            f"確認できないため飛ばしました: {src.name} ({error.strerror})"
        ) from error


# {
#   責務: [ _copy_exclusive: 開いた元ファイルを上書きせずに複写し、複写先の SHA-256 とサイズを返す ]
#   処理: [ 1: 複写先を排他的作成（xb）で開く 2: 開いた元から読んだ分を書きながらハッシュに足す 3: 書き終えたらサイズを数える ]
#   引数: [ reader: 開いた元ファイル（パスを開き直さず、この実体を読む）, dst: 複写先（存在しないこと） ]
#   戻り値: [ entry: name・sha256・size を持つ辞書 ]
#   エラー: [ dst が既にあれば FileExistsError ]
# }
def _copy_exclusive(reader: BinaryIO, dst: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with open(dst, "xb") as writer:
        for chunk in iter(lambda: reader.read(CHUNK_SIZE), b""):
            writer.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    return {"name": dst.name, "sha256": digest.hexdigest(), "size": size}


# {
#   責務: [ _write_json_exclusive: JSONを上書きせずに新規作成し、SHA-256 とサイズを返す ]
#   処理: [ 1: 文字列を UTF-8 にする 2: 排他的作成で書く 3: 書いた内容のハッシュとサイズを返す ]
#   引数: [ dst: 書き出し先（存在しないこと）, data: JSONにできる値 ]
#   戻り値: [ entry: name・sha256・size を持つ辞書 ]
#   エラー: [ dst が既にあれば FileExistsError ]
# }
def _write_json_exclusive(dst: Path, data: Any) -> dict[str, Any]:
    payload = (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    with open(dst, "xb") as handle:
        handle.write(payload)
    return {
        "name": dst.name,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size": len(payload),
    }


# {
#   責務: [ _is_link_or_junction: 与えたフォルダが既存のシンボリックリンクまたはジャンクションかを判定する ]
#   処理: [ 1: 実体が無ければ偽にする 2: シンボリックリンクか確かめる 3: Windows以外なら偽にする 4: Python 3.12以降は is_junction で、3.11以前は lstat の再解析点属性で確かめる 5: 判定に失敗したら安全側としてリンク扱い（真）にする ]
#   引数: [ folder: 調べるパス ]
#   戻り値: [ 真ならリンクまたはジャンクション（または判定不能）、偽ならそれ以外 ]
#   副作用: [ なし ]
#   エラー: [ なし。判定中の例外は捕まえて真を返す ]
#   補足: [ 再解析点の属性は、ジャンクション以外の再解析点も真にする（安全側） ]
# }
def _is_link_or_junction(folder: Path) -> bool:
    if not os.path.lexists(folder):
        return False
    if folder.is_symlink() or os.path.islink(folder):
        return True
    # ジャンクションは Windows にだけあるため、他の環境では判定しない
    if sys.platform != "win32":
        return False
    try:
        if _HAS_IS_JUNCTION:
            return bool(folder.is_junction())
        attributes = _reparse_attributes(folder)
    except (OSError, AttributeError, TypeError, ValueError):
        # 判定できなければ安全側（リンク扱い）に倒し、書き出しを拒否する
        return True
    return bool(attributes & _FILE_ATTRIBUTE_REPARSE_POINT)


# {
#   責務: [ _reparse_attributes: パスのファイル属性（Windowsの再解析点を含む）を、リンクをたどらずに取る ]
#   処理: [ 1: os.lstat の st_file_attributes を読む ]
#   引数: [ folder: 調べるパス ]
#   戻り値: [ attributes: ファイル属性のビット値 ]
#   エラー: [ 取得できなければ OSError、属性が無ければ AttributeError ]
#   補足: [ Python 3.11 のジャンクション判定に使う。呼び出しを1か所にまとめ、試験で失敗を再現できるようにしている ]
# }
def _reparse_attributes(folder: Path) -> int:
    return int(os.lstat(folder).st_file_attributes)


# {
#   責務: [ _check_target: 出力先の状態を確かめ、書かない名前が既にあれば拒否する ]
#   処理: [ 1: 出力先と、その上位の既存フォルダ（ドライブの根まで）がシンボリックリンクかジャンクションなら拒否する 2: 出力先がファイルなら拒否する 3: 出力先が無ければ作る 4: 作る予定の名前が既にあれば何も書かずに失敗させる ]
#   引数: [ out: 出力先フォルダ, names: 作る予定のファイル名の一覧 ]
#   戻り値: [ なし ]
#   副作用: [ 出力先フォルダを作ることがある ]
#   エラー: [ 出力先または上位の既存フォルダがリンク、または出力先がファイルの場合は ValueError。同名ファイルがあれば FileExistsError ]
# }
def _check_target(out: Path, names: Iterable[str]) -> None:
    # 上位のリンクを通して別の場所へ書かないよう、出力先から根まで既存のものを確かめる
    for folder in (out, *out.parents):
        if _is_link_or_junction(folder):
            raise ValueError(f"出力先の経路にリンクがあるため書き出しません: {folder}")
    if out.exists() and not out.is_dir():
        raise ValueError(f"出力先がフォルダではありません: {out}")
    out.mkdir(parents=True, exist_ok=True)
    existing = [name for name in names if (out / name).exists() or (out / name).is_symlink()]
    if existing:
        raise FileExistsError(f"既存のファイルを上書きしないため中止しました: {existing}")


# {
#   責務: [ export_outputs: 選んだ画像と秘密を除いた設定を出力先へ書き出し、マニフェストを作る ]
#   処理: [ 1: 元フォルダの画像候補を列挙する 2: 大文字小文字だけが違う同名を1件に絞る 3: 書く名前が出力先に無いか先に確かめる 4: 列挙時の実体を控え、開く直前と開いた後に検査してから排他的に複写し、ハッシュを記録する 5: 設定があれば秘密を除いて settings.json を書く 6: 一覧と飛ばした理由を manifest.json に書く ]
#   引数: [ src: 元フォルダ, out: 出力先フォルダ, settings: 利用者設定（Noneなら設定を書かない）, names: 書き出す画像名の集合（Noneなら全部） ]
#   戻り値: [ manifest: files（name・sha256・size の一覧）と skipped（name・reason の一覧）を持つ辞書 ]
#   副作用: [ 出力先フォルダと各ファイルを作る。既存ファイルは変えない ]
#   エラー: [ 元が無い・リンク・指定名が無い場合は ValueError。既存ファイルがあれば FileExistsError。出力先に何も書く前に検査する ]
#   補足: [ 途中で書き込みに失敗した場合、書けた分は残す（自動削除しない）。検査で飛ばした画像は書かず skipped に理由を残す ]
# }
def export_outputs(
    src: Path,
    out: Path,
    settings: dict[str, Any] | None = None,
    names: set[str] | None = None,
) -> dict[str, Any]:
    src = Path(src)
    out = Path(out)
    if src.is_symlink() or not src.is_dir():
        raise ValueError(f"元フォルダが存在しないかリンクです: {src}")
    images = _list_images(src, names)
    # 大文字小文字だけが違う同名は後の1件を書かず、理由だけ記録する
    images, skipped = _split_case_collisions(images)
    # 書く予定の名前をすべて先に決め、1つでも衝突すれば何も書かない
    planned = [image.name for image in images]
    if settings is not None:
        planned.append(SETTINGS_NAME)
    planned.append(MANIFEST_NAME)
    _check_target(out, planned)

    # 列挙時の実体を控え、開く直前に同じものか比べられるようにする（控えられない時は None）
    snapshots: dict[Path, os.stat_result | None] = {}
    for image in images:
        try:
            snapshots[image] = _lstat_source(image)
        except OSError:
            snapshots[image] = None

    files: list[dict[str, Any]] = []
    for image in images:
        try:
            reader = _open_source_checked(image, snapshots[image])
        except SourceSkipped as error:
            skipped.append({"name": image.name, "reason": str(error)})
            continue
        with reader:
            files.append(_copy_exclusive(reader, out / image.name))
    if settings is not None:
        files.append(_write_json_exclusive(out / SETTINGS_NAME, sanitize_settings(settings)))
    manifest = {"files": files, "skipped": skipped}
    _write_json_exclusive(out / MANIFEST_NAME, manifest)
    return manifest
