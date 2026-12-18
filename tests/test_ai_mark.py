"""AI生成の表示（F48）: 生成PNGのtEXtチャンクと、既定の出力が変わらないことを確かめる。"""

from __future__ import annotations

import struct
import zlib

from image_drawer.inference.png import (
    AI_MARK_TEXT,
    SIGNATURE,
    decode_png_rgba,
    encode_png_rgba,
)

WIDTH, HEIGHT = 7, 5
RGBA = bytes(
    (x * 7 + y * 13 + c * 31) % 256 for y in range(HEIGHT) for x in range(WIDTH) for c in range(4)
)


# {
#   責務: [ _read_chunks: PNGのchunkを順に読み、CRCを検査して(種類, 中身)の列にする ]
#   引数: [ data: PNGのバイト列 ]
#   戻り値: [ list[tuple[bytes, bytes]]: chunkの種類と中身の列 ]
#   エラー: [ AssertionError: 署名・CRCが不正 ]
# }
def _read_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    assert data.startswith(SIGNATURE)
    chunks: list[tuple[bytes, bytes]] = []
    position = len(SIGNATURE)
    while position < len(data):
        length, kind = struct.unpack(">I4s", data[position : position + 8])
        body = data[position + 8 : position + 8 + length]
        crc = struct.unpack(">I", data[position + 8 + length : position + 12 + length])[0]
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        chunks.append((kind, body))
        position += 12 + length
        if kind == b"IEND":
            break
    return chunks


# {
#   責務: [ test_ai_mark_adds_description_text_chunk: ai_mark=Trueで、tEXt(Description)の印が1つ入ることを確かめる ]
#   引数: [ ]
#   戻り値: [ None ]
# }
def test_ai_mark_adds_description_text_chunk() -> None:
    png = encode_png_rgba(WIDTH, HEIGHT, RGBA, ai_mark=True)
    texts = [body for kind, body in _read_chunks(png) if kind == b"tEXt"]
    assert texts == [AI_MARK_TEXT]
    key, value = texts[0].split(b"\x00", 1)
    assert key == b"Description"
    text = value.decode("ascii")
    assert "AI-generated" in text
    assert "Image Drawer" in text
    assert "AI Generated Mark v1 (F48)" in text


# {
#   責務: [ test_ai_mark_is_placed_after_ihdr_and_before_idat: tEXtの位置がIHDRの直後・IDATの前であることを確かめる ]
#   引数: [ ]
#   戻り値: [ None ]
# }
def test_ai_mark_is_placed_after_ihdr_and_before_idat() -> None:
    kinds = [kind for kind, _ in _read_chunks(encode_png_rgba(WIDTH, HEIGHT, RGBA, ai_mark=True))]
    assert kinds == [b"IHDR", b"tEXt", b"IDAT", b"IEND"]


# {
#   責務: [ test_ai_marked_png_decodes_to_same_pixels: 印を入れてもdecode_png_rgbaで同じ画素に戻ることを確かめる ]
#   引数: [ ]
#   戻り値: [ None ]
# }
def test_ai_marked_png_decodes_to_same_pixels() -> None:
    png = encode_png_rgba(WIDTH, HEIGHT, RGBA, ai_mark=True)
    assert decode_png_rgba(png) == (WIDTH, HEIGHT, RGBA)


# {
#   責務: [ test_default_output_has_no_mark_and_keeps_pixels: 既定(ai_mark省略)の出力は印を含まず、従来どおり同じ画素に戻ることを確かめる ]
#   引数: [ ]
#   戻り値: [ None ]
# }
def test_default_output_has_no_mark_and_keeps_pixels() -> None:
    plain = encode_png_rgba(WIDTH, HEIGHT, RGBA)
    explicit_off = encode_png_rgba(WIDTH, HEIGHT, RGBA, ai_mark=False)
    assert plain == explicit_off
    assert all(kind != b"tEXt" for kind, _ in _read_chunks(plain))
    assert decode_png_rgba(plain) == (WIDTH, HEIGHT, RGBA)


# {
#   責務: [ test_mark_does_not_change_pixel_data: 印の有無で画素データ(IDATを展開した内容)が変わらないことを確かめる ]
#   引数: [ ]
#   戻り値: [ None ]
# }
def test_mark_does_not_change_pixel_data() -> None:
    def idat_raw(png: bytes) -> bytes:
        data = b"".join(body for kind, body in _read_chunks(png) if kind == b"IDAT")
        return zlib.decompress(data)

    assert idat_raw(encode_png_rgba(WIDTH, HEIGHT, RGBA)) == idat_raw(
        encode_png_rgba(WIDTH, HEIGHT, RGBA, ai_mark=True)
    )
