"""Engine.render()の合成の再利用が、毎回作り直す合成と一致し、入力が変わらない間だけ働くことを確認する。"""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from episode_helpers import full_episode
from stage_helpers import erase_v2, line_samples, model

from image_drawer.drawing import DrawingError, Engine
from image_drawer.drawing import engine as engine_module
from image_drawer.drawing.episode_io import loads_episode
from image_drawer.drawing.models import LAYER_ROLES_Z_ORDER
from image_drawer.drawing.pixels import _composite_on_white_python


GOLDEN = Path(__file__).parent / "fixtures" / "drawing_process_v1" / "golden_episode.json"


# {
#   "責務": "fresh_composite: 再利用を通さず、可視レイヤーを純Python版で合成し直す",
#   "処理": ["可視レイヤーを集める", "v2はroleのz順に並べる", "純Python版で合成する"],
#   "引数": {"engine": "対象のEngine"},
#   "戻り値": {"rgba": "合成結果"}
# }
def fresh_composite(engine: Engine) -> bytes:
    state = engine.state
    layers = [layer for layer in state.layers if layer.visible]
    if state.profile == engine_module.RENDERER_V2:
        layers.sort(key=lambda layer: LAYER_ROLES_Z_ORDER.index(layer.role))
    return _composite_on_white_python([layer.pixels for layer in layers], state.width, state.height)


# {
#   "責務": "count_composes: 実際に合成した回数を数える",
#   "処理": ["engineモジュールの合成関数を数える関数へ差し替える"],
#   "引数": {"monkeypatch": "pytestのfixture"},
#   "戻り値": {"calls": "呼び出しごとに要素が1つ増える一覧"}
# }
def count_composes(monkeypatch) -> list[int]:
    calls: list[int] = []
    original = engine_module.composite_on_white

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(engine_module, "composite_on_white", counted)
    return calls


# {
#   "責務": "painted_engine: 2枚のレイヤーへ違う色の線を引いたEngineを作る",
#   "処理": ["role違いのレイヤーを2枚作り、それぞれに線を引く"],
#   "引数": [],
#   "戻り値": {"engine": "v2のEngine"}
# }
def painted_engine() -> Engine:
    engine = Engine(16, 16, seed=3)
    for layer_id, role, color in (("low", "rough", 0), ("high", "sketch", 40)):
        for action in (
            model("create_layer", {"layer_id": layer_id, "name": layer_id, "role": role}),
            model("select_layer", {"layer_id": layer_id}),
            model("select_brush", {"brush_id": "ink_gpen"}),
            model("select_color", {"color_id": color}),
            model("stroke_v2", {"samples": line_samples((1, 1), (14, 14))}),
        ):
            engine.apply(action)
    return engine


# {
#   "責務": "test_unchanged_pixels_are_composed_once: 画素を変えないActionの後は合成し直さない",
#   "処理": ["色の選択とレイヤーの選択を挟んでrenderし、合成の回数と結果を確かめる"],
#   "引数": {"monkeypatch": "pytestのfixture"},
#   "戻り値": []
# }
def test_unchanged_pixels_are_composed_once(monkeypatch) -> None:
    engine = painted_engine()
    calls = count_composes(monkeypatch)
    first = engine.render().rgba
    engine.apply(model("select_color", {"color_id": 7}))
    engine.apply(model("select_layer", {"layer_id": "low"}))
    assert engine.render().rgba is first
    assert len(calls) == 1


@pytest.mark.parametrize(
    "change",
    [
        lambda e: e.apply(model("stroke_v2", {"samples": line_samples((14, 1), (1, 14))})),
        lambda e: e.apply(model("set_layer_visibility", {"layer_id": "low", "visible": False})),
        lambda e: e.state.find_layer("high").pixels.data.__setitem__(
            slice(0, 4), b"\x09\x08\x07\xff"
        ),
        lambda e: e.state.find_layer("high").pixels.paint_over(0, 15, (1, 2, 3), 200),
        lambda e: e.state.find_layer("high").pixels.clear_pixel(1, 1),
        lambda e: e.state.find_layer("high").pixels.erase_alpha(1, 1, 128),
    ],
    ids=["stroke", "visibility", "direct-write", "paint", "clear", "erase"],
)
# {
#   "責務": "test_change_is_composed_again: 画素か表示が変わると、作り直した合成と一致する新しい画像を返す",
#   "処理": ["renderする", "状態を変える", "再びrenderして、変化と一致を確かめる"],
#   "引数": {"change": "Engineを変える操作"},
#   "戻り値": []
# }
def test_change_is_composed_again(change) -> None:
    engine = painted_engine()
    before = engine.render().rgba
    change(engine)
    after = engine.render().rgba
    assert after != before
    assert after == fresh_composite(engine)


# {
#   "責務": "test_layer_order_change_is_composed_again: 重ね順だけが変わっても合成し直す",
#   "処理": ["2枚のroleを入れ替えてrenderし、作り直した合成と比べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_layer_order_change_is_composed_again() -> None:
    engine = painted_engine()
    before = engine.render().rgba
    low, high = engine.state.find_layer("low"), engine.state.find_layer("high")
    low.role, high.role = high.role, low.role
    after = engine.render().rgba
    assert after != before
    assert after == fresh_composite(engine)


# {
#   "責務": "test_failed_group_restores_the_composite: 失敗して戻したグループの後は、元の合成と一致する",
#   "処理": ["途中のrenderを挟めないグループを失敗させ、戻した後のrenderを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_failed_group_restores_the_composite() -> None:
    engine = painted_engine()
    before = engine.render().rgba
    with pytest.raises(DrawingError):
        engine.apply_group(
            [
                model("set_layer_visibility", {"layer_id": "low", "visible": False}),
                model("select_layer", {"layer_id": "missing"}),
            ]
        )
    assert engine.render().rgba == before == fresh_composite(engine)


@pytest.mark.parametrize(
    "episode",
    [lambda: loads_episode(GOLDEN.read_text(encoding="utf-8")), full_episode],
    ids=["v1-golden", "v2-full"],
)
# {
#   "責務": "test_every_event_matches_a_fresh_composite: Episodeの各適用単位の後の合成が、作り直した合成と一致する",
#   "処理": ["同じ寸法とseedのEngineへ順に適用し、毎回比べる"],
#   "引数": {"episode": "Episodeを返す関数"},
#   "戻り値": []
# }
def test_every_event_matches_a_fresh_composite(episode) -> None:
    source = episode()
    engine = Engine(source.width, source.height, source.renderer_version, seed=source.seed)
    pending = []
    for event in source.events:
        pending.append(event)
        if event.group is not None and event.group.index + 1 < event.group.size:
            continue
        if len(pending) == 1:
            engine.apply(pending[0])
        else:
            engine.apply_group(pending)
        pending = []
        assert engine.render().rgba == fresh_composite(engine)
    assert not pending


@pytest.mark.parametrize("seed", range(4))
# {
#   "責務": "test_random_actions_match_a_fresh_composite: 乱数の描画・消去・表示切替の後も一致する",
#   "処理": ["乱数のActionを適用し、拒否されたものを含めて毎回比べる"],
#   "引数": {"seed": "乱数の種"},
#   "戻り値": []
# }
def test_random_actions_match_a_fresh_composite(seed: int) -> None:
    rng = random.Random(seed)
    engine = painted_engine()
    for _ in range(60):
        layer_id = rng.choice(["low", "high"])
        points = [(rng.randrange(16), rng.randrange(16)) for _ in range(2)]
        action = rng.choice(
            [
                model("select_layer", {"layer_id": layer_id}),
                model("select_brush", {"brush_id": rng.choice(["ink_gpen", "eraser_hard"])}),
                model("select_color", {"color_id": rng.randrange(256)}),
                model("stroke_v2", {"samples": line_samples(*points)}),
                erase_v2(*points),
                model(
                    "set_layer_visibility",
                    {"layer_id": layer_id, "visible": rng.random() < 0.6},
                ),
            ]
        )
        try:
            engine.apply(action)
        except DrawingError:
            pass
        assert engine.render().rgba == fresh_composite(engine)
