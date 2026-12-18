"""生成物と利用者設定を指定フォルダへ書き出す純粋な処理。

GUIには依存しない。既存ファイルは上書きせず、シンボリックリンクは追従しない。
"""

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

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


# {
#   責務: [ sanitize_settings: 設定から秘密らしいキーとその値を取り除く ]
#   処理: [ 1: 辞書のキーを小文字にして秘密の部分文字列と照合する 2: 一致したキーは値ごと除く 3: 残りの値は辞書・リストを再帰的に処理する ]
#   引数: [ settings: 利用者の設定（JSONにできる値） ]
#   戻り値: [ clean: 秘密を除いた新しい設定。元の値は変えない ]
#   補足: [ キー名だけで判定する。値の中身は見ない ]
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
#   責務: [ _copy_exclusive: 1つのファイルを上書きせずに複写し、複写先の SHA-256 とサイズを返す ]
#   処理: [ 1: 複写先を排他的作成（xb）で開く 2: 読んだ分を書きながらハッシュに足す 3: 書き終えたらサイズを数える ]
#   引数: [ src: 元ファイル, dst: 複写先（存在しないこと） ]
#   戻り値: [ entry: name・sha256・size を持つ辞書 ]
#   エラー: [ dst が既にあれば FileExistsError ]
# }
def _copy_exclusive(src: Path, dst: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with open(src, "rb") as reader, open(dst, "xb") as writer:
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
#   責務: [ _check_target: 出力先の状態を確かめ、書かない名前が既にあれば拒否する ]
#   処理: [ 1: 出力先がシンボリックリンクなら拒否する 2: 出力先が無ければ作る 3: 作る予定の名前が既にあれば何も書かずに失敗させる ]
#   引数: [ out: 出力先フォルダ, names: 作る予定のファイル名の一覧 ]
#   戻り値: [ なし ]
#   副作用: [ 出力先フォルダを作ることがある ]
#   エラー: [ 出力先がリンク、またはファイルの場合は例外。同名ファイルがあれば FileExistsError ]
# }
def _check_target(out: Path, names: Iterable[str]) -> None:
    if out.is_symlink():
        raise ValueError(f"出力先がシンボリックリンクのため書き出しません: {out}")
    if out.exists() and not out.is_dir():
        raise ValueError(f"出力先がフォルダではありません: {out}")
    out.mkdir(parents=True, exist_ok=True)
    existing = [name for name in names if (out / name).exists() or (out / name).is_symlink()]
    if existing:
        raise FileExistsError(f"既存のファイルを上書きしないため中止しました: {existing}")


# {
#   責務: [ export_outputs: 選んだ画像と秘密を除いた設定を出力先へ書き出し、マニフェストを作る ]
#   処理: [ 1: 元フォルダの画像候補を列挙する 2: 書く名前が出力先に無いか先に確かめる 3: 画像を排他的に複写しハッシュを記録する 4: 設定があれば秘密を除いて settings.json を書く 5: 一覧を manifest.json に書く ]
#   引数: [ src: 元フォルダ, out: 出力先フォルダ, settings: 利用者設定（Noneなら設定を書かない）, names: 書き出す画像名の集合（Noneなら全部） ]
#   戻り値: [ manifest: files（name・sha256・size の一覧）を持つ辞書 ]
#   副作用: [ 出力先フォルダと各ファイルを作る。既存ファイルは変えない ]
#   エラー: [ 元が無い・リンク・指定名が無い場合は ValueError。既存ファイルがあれば FileExistsError。出力先に何も書く前に検査する ]
#   補足: [ 途中で書き込みに失敗した場合、書けた分は残す（自動削除しない） ]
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
    # 書く予定の名前をすべて先に決め、1つでも衝突すれば何も書かない
    planned = [image.name for image in images]
    if settings is not None:
        planned.append(SETTINGS_NAME)
    planned.append(MANIFEST_NAME)
    _check_target(out, planned)

    files: list[dict[str, Any]] = []
    for image in images:
        files.append(_copy_exclusive(image, out / image.name))
    if settings is not None:
        files.append(_write_json_exclusive(out / SETTINGS_NAME, sanitize_settings(settings)))
    manifest = {"files": files}
    _write_json_exclusive(out / MANIFEST_NAME, manifest)
    return manifest
