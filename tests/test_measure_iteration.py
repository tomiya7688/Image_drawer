"""scripts/measure_iteration.py の区分集計(内側を除く時間・封・元への復元)の試験。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import measure_iteration  # noqa: E402


# {
#   責務: [ test_outer_phase_excludes_inner_and_sealed_phase_does_not_split: 区分の時間が二重に数えられないことを確かめる ]
#   引数: [ monkeypatch: 時計を決まった値へ差し替える ]
#   戻り値: []
# }
def test_outer_phase_excludes_inner_and_sealed_phase_does_not_split(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(measure_iteration.time, "perf_counter", lambda: now[0])
    clock = measure_iteration.PhaseClock()

    def spend(seconds):
        now[0] += seconds

    inner = clock.wrap("paint", lambda: spend(3.0))

    def outer_body():
        spend(1.0)
        inner()

    clock.wrap("controller", outer_body)()
    clock.wrap("replay_check", outer_body, seal=True)()

    assert clock.seconds == {"controller": 1.0, "paint": 3.0, "replay_check": 4.0}
    # 封をした区分の内側の呼び出しは件数にも入れない。
    assert clock.counts["paint_calls"] == 1


# {
#   責務: [ test_instrumented_restores_originals: 計測後に学習の関数が元へ戻ることを確かめる ]
#   戻り値: []
# }
def test_instrumented_restores_originals():
    from image_drawer.drawing import Engine, raster_v2
    from image_drawer.training import trainer

    before = (Engine.render, raster_v2.paint_stamps, trainer.verify_trial_replay)
    with measure_iteration.instrumented(measure_iteration.PhaseClock()):
        assert Engine.render is not before[0]
    assert (Engine.render, raster_v2.paint_stamps, trainer.verify_trial_replay) == before
