"""元画像に付いている作者のprompt(同名の.txt・.caption、PNGの生成メタデータ)を読む。

画像から推定した文より、作者が書いた文のほうが主題・画風を正確に表す。読むのはpromptの文だけで、
生成の設定値・seed・モデル名・パス・EXIFの位置情報や機器情報は読まない。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SIDECAR_SUFFIXES = (".txt", ".caption")
MAX_CHARS = 1000
MAX_SIDECAR_BYTES = 16 * 1024
# A1111形式の"parameters"で、promptの終わりを示す行頭の見出し
_A1111_END = re.compile(r"^(Negative prompt:|Steps:)", re.MULTILINE)
_TEXT_NODE_TYPES = ("CLIPTextEncode", "CLIPTextEncodeSDXL")


# {
#   責務: [
#     SourcePrompt: 元画像から読んだ作者のpromptと、その出どころ
#   ]
#   フィールド: [ text: 整えたprompt(MAX_CHARS以内), origin: "sidecar" / "a1111" / "comfyui" ]
# }
@dataclass(frozen=True, slots=True)
class SourcePrompt:
    text: str
    origin: str


# {
#   責務: [ _clean: 空白を畳み、長すぎる文を切り、空ならNoneを返す ]
# }
def _clean(text: str) -> str | None:
    text = " ".join(text.split())
    return text[:MAX_CHARS] or None


# {
#   責務: [ _from_sidecar: 画像と同じ名前の.txt/.captionを読む ]
#   処理: [ 1: 拡張子の候補を順に探す 2: 上限を超える大きさは読まない 3: UTF-8で読む(不正な文字は無視) ]
#   引数: [ path: 元画像のパス ]
#   戻り値: [ text: 整えた文。無ければNone ]
# }
def _from_sidecar(path: Path) -> str | None:
    for suffix in SIDECAR_SUFFIXES:
        sidecar = path.with_suffix(suffix)
        try:
            if sidecar.is_file() and not sidecar.is_symlink():
                if sidecar.stat().st_size > MAX_SIDECAR_BYTES:
                    continue
                cleaned = _clean(sidecar.read_text(encoding="utf-8", errors="ignore"))
                if cleaned:
                    return cleaned
        except OSError:
            continue
    return None


# {
#   責務: [ _from_a1111: "parameters"から、Negative prompt・設定値より前のpromptだけを取る ]
# }
def _from_a1111(parameters: str) -> str | None:
    match = _A1111_END.search(parameters)
    return _clean(parameters[: match.start()] if match else parameters.split("\n")[0])


# {
#   責務: [
#     _from_comfyui: ComfyUIの"prompt"(JSON)から、肯定側のテキスト入力を取る
#   ]
#   処理: [
#     1: サンプラーのpositive入力が指すCLIPTextEncodeを優先 2: 無ければ、文字列のtextを持つ
#     CLIPTextEncodeのうち最初のもの。他のノードの値(seed・モデル名など)は読まない
#   ]
# }
def _from_comfyui(raw: str) -> str | None:
    try:
        graph = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(graph, dict):
        return None

    def text_of(node: Any) -> str | None:
        if isinstance(node, dict) and node.get("class_type") in _TEXT_NODE_TYPES:
            value = (node.get("inputs") or {}).get("text")
            return _clean(value) if isinstance(value, str) else None
        return None

    for node in graph.values():
        if isinstance(node, dict):
            positive = (node.get("inputs") or {}).get("positive")
            if isinstance(positive, list) and positive and str(positive[0]) in graph:
                found = text_of(graph[str(positive[0])])
                if found:
                    return found
    for node in graph.values():
        found = text_of(node)
        if found:
            return found
    return None


# {
#   責務: [
#     read_source_prompt: 元画像の作者promptを読む。同名のテキストを優先し、無ければPNGのメタデータ
#   ]
#   処理: [ 1: 同名の.txt/.caption 2: PNGのtextチャンク"parameters"(A1111) 3: "prompt"(ComfyUI) ]
#   引数: [ path: 元画像のパス ]
#   戻り値: [ source: SourcePrompt。無い・読めない場合はNone ]
# }
def read_source_prompt(path: Path) -> SourcePrompt | None:
    text = _from_sidecar(path)
    if text:
        return SourcePrompt(text, "sidecar")
    if path.suffix.lower() != ".png":
        return None
    try:
        from PIL import Image

        with Image.open(path) as image:
            info = dict(image.info)
    except (OSError, ValueError):
        return None
    parameters = info.get("parameters")
    if isinstance(parameters, str):
        text = _from_a1111(parameters)
        if text:
            return SourcePrompt(text, "a1111")
    comfy = info.get("prompt")
    if isinstance(comfy, str):
        text = _from_comfyui(comfy)
        if text:
            return SourcePrompt(text, "comfyui")
    return None
