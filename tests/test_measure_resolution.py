"""S-0の再生(座標のk倍と太さの規則)の試験。"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from image_drawer.teacher import TeacherPainter  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "measure_resolution", Path(__file__).parents[1] / "scripts" / "measure_resolution.py"
)
measure_resolution = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(measure_resolution)


# {"責務": "座標のk倍が画素中心を保ち端を越えないことを確かめる", "処理": ["代表値を照合する"], "引数": [], "戻り値": []}
def test_scale_q8_keeps_pixel_centres_and_clips():
    assert measure_resolution.scale_q8(256, 2, 8) == 640  # 画素1の中心は2倍で画素2.5
    assert measure_resolution.scale_q8(0, 4, 8) == 384
    assert measure_resolution.scale_q8(7 * 256, 2, 8) <= 15 * 256


# {"責務": "等倍の再生の一致と、比例の規則の差が小さいことを確かめる", "処理": ["小さい絵を教師で描き、再生して比べる"], "引数": [], "戻り値": []}
def test_replay_identity_and_proportional_is_closest():
    pixels = np.full((16, 16, 3), 255, dtype=np.uint8)
    pixels[4:12, 4:12] = (200, 30, 30)
    result = TeacherPainter(16).paint(pixels)
    base, rejected = measure_resolution.replay(result.actions, 16, 1, "fixed")
    assert rejected == 0
    assert np.array_equal(base, result.image)
    errors = {}
    for rule in ("fixed", "proportional"):
        large, _ = measure_resolution.replay(result.actions, 16, 4, rule)
        assert large.shape == (64, 64, 3)
        errors[rule] = measure_resolution.shrunk_mae(large, base)
    assert errors["proportional"] < errors["fixed"]


# {"責務": "不正な引数と画像の不足を、出力を書かずに拒否することを確かめる", "処理": ["画像のある場所で不正な引数を渡し、理由の文を照合する"], "引数": ["extra: 追加の引数", "message: 期待する理由", "images: 置く画像の数"], "戻り値": []}
@pytest.mark.parametrize(
    ("extra", "message", "images"),
    [
        (["--n", "0"], "--nと--side", 1),
        (["--factors", "1"], "--factors", 1),
        (["--factors", "2", "2"], "--factors", 1),
        (["--side", "65"], "使えません", 1),
        (["--side", "512", "--factors", "4"], "使えません", 1),
        ([], "画像が足りません", 0),
    ],
)
def test_main_rejects_bad_arguments_and_missing_images(tmp_path, capsys, extra, message, images):
    for index in range(images):
        Image.new("RGB", (8, 8)).save(tmp_path / f"{index}.png")
    argv = ["--images", str(tmp_path), "--out", str(tmp_path / "out.json"), "--n", "1", *extra]
    with pytest.raises(SystemExit):
        measure_resolution.main(argv)
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out.json").exists()


# {"責務": "読めない画像の除外理由に絶対パスが残らないことを確かめる", "処理": ["壊れた画像と正常な画像を置いて実行し、報告の理由を調べる"], "引数": [], "戻り値": []}
def test_skipped_reasons_do_not_contain_private_paths(tmp_path, monkeypatch):
    images = tmp_path / "private_dir_name"
    images.mkdir()
    (images / "broken.png").write_bytes(b"not an image")
    pixels = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(images / "ok.png")
    out = tmp_path / "out.json"
    monkeypatch.setattr(measure_resolution.random.Random, "shuffle", lambda self, items: None)
    argv = [
        "--images",
        str(images),
        "--out",
        str(out),
        "--n",
        "1",
        "--side",
        "64",
        "--factors",
        "2",
    ]
    assert measure_resolution.main(argv) == 0
    text = out.read_text(encoding="utf-8")
    assert str(tmp_path) not in text and "private_dir_name" not in text and "broken" not in text
    assert measure_resolution.json.loads(text)["skipped"]["count"] == 1


# {"責務": "有効な画像が--nに足りない時に、エラー終了して報告を作らないことを確かめる", "処理": ["壊れた画像と正常な画像を1枚ずつ置き --n 2 で実行する"], "引数": [], "戻り値": []}
def test_main_fails_without_report_when_valid_images_are_fewer_than_n(tmp_path, capsys):
    images = tmp_path / "images"
    images.mkdir()
    (images / "broken.png").write_bytes(b"not an image")
    pixels = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(images / "ok.png")
    out = tmp_path / "out.json"
    argv = [
        "--images",
        str(images),
        "--out",
        str(out),
        "--n",
        "2",
        "--side",
        "64",
        "--factors",
        "2",
    ]
    with pytest.raises(SystemExit) as raised:
        measure_resolution.main(argv)
    assert raised.value.code != 0
    assert "読める画像が足りません" in capsys.readouterr().err
    assert not out.exists()


# {"責務": "除外理由を固定コードで区別し、画素数超過を除外へ含めることを確かめる", "処理": ["GIF・壊れた画像・画素数超過を与えて理由コードを照合する"], "引数": [], "戻り値": []}
def test_skip_reasons_are_distinguished_and_pixel_bomb_is_skipped(tmp_path, monkeypatch):
    images = tmp_path / "private_images"
    images.mkdir()
    frames = [Image.new("RGB", (8, 8), (i * 80, 0, 0)) for i in range(2)]
    frames[0].save(images / "anim.gif", save_all=True, append_images=frames[1:])
    (images / "broken.png").write_bytes(b"not an image")
    Image.new("RGB", (8, 8)).save(images / "huge.png")
    pixels = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(images / "ok.png")
    real = measure_resolution.load_normalized

    def fake(path):
        if path.name == "huge.png":
            raise Image.DecompressionBombError("too many pixels")  # 本物の巨大画像を作らない
        return real(path)

    monkeypatch.setattr(measure_resolution, "load_normalized", fake)
    monkeypatch.setattr(measure_resolution.random.Random, "shuffle", lambda self, items: None)
    out = tmp_path / "out.json"
    argv = [
        "--images",
        str(images),
        "--out",
        str(out),
        "--n",
        "1",
        "--side",
        "64",
        "--factors",
        "2",
    ]
    assert measure_resolution.main(argv) == 0
    text = out.read_text(encoding="utf-8")
    skipped = measure_resolution.json.loads(text)["skipped"]
    # 並びは anim, broken, huge, ok の順なので、ok の前の3枚が除外される
    assert skipped["reasons"] == {
        "animated_or_multiframe": 1,
        "unreadable": 1,
        "pixels_exceeded": 1,
    }
    assert "private_images" not in text and "anim.gif" not in text and "huge" not in text
