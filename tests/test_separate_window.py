import pytest

from image_drawer.gui import separate_window as sw


# {
#   責務: [ test_detach_keeps_tab_and_remembers_position: 切り離しでタブ名と元の位置が保たれ、別窓になることを確かめる ]
#   処理: [ 1: タブ内の状態を作る 2: detach を呼ぶ 3: 別窓・タブ名・位置を確かめる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_detach_keeps_tab_and_remembers_position():
    state = sw.detach(sw.TabPlacement("generation"), 1)

    assert state.placement == sw.DETACHED
    assert state.tab_id == "generation"
    assert state.index == 1


# {
#   責務: [ test_reattach_returns_to_docked_with_same_position: 戻すとタブ内に戻り、覚えた位置が残ることを確かめる ]
#   処理: [ 1: 別窓の状態を作る 2: reattach を呼ぶ 3: タブ内の状態と位置を確かめる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_reattach_returns_to_docked_with_same_position():
    state = sw.reattach(sw.detach(sw.TabPlacement("generation"), 2))

    assert state == sw.TabPlacement("generation", sw.DOCKED, 2)


# {
#   責務: [ test_round_trip_restores_original_state: 切り離しと戻しを繰り返しても元の状態に戻ることを確かめる ]
#   処理: [ 1: タブ内の状態から切り離しと戻しを2回ずつ行う 2: 最初の状態と一致するか確かめる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_round_trip_restores_original_state():
    original = sw.TabPlacement("generation", sw.DOCKED, 1)
    state = original
    for _ in range(2):
        state = sw.reattach(sw.detach(state, state.index))

    assert state == original


# {
#   責務: [ test_invalid_transitions_raise: 同じ置き場所への二重の切り離し・戻しを拒否することを確かめる ]
#   処理: [ 1: 別窓の状態で detach を呼ぶ 2: タブ内の状態で reattach を呼ぶ 3: どちらも ValueError になるか確かめる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
def test_invalid_transitions_raise():
    detached = sw.detach(sw.TabPlacement("generation"), 0)
    docked = sw.TabPlacement("generation")

    with pytest.raises(ValueError):
        sw.detach(detached, 0)
    with pytest.raises(ValueError):
        sw.reattach(docked)


# {
#   責務: [ test_insertion_index_clamps_to_tab_range: 戻す位置が現在のタブ数の範囲に収まることを確かめる ]
#   処理: [ 1: 範囲内・範囲外（負・超過）の位置を渡す 2: 丸めた結果を確かめる ]
#   引数: [ なし ]
#   戻り値: [ なし ]
# }
@pytest.mark.parametrize(
    ("tab_count", "remembered", "expected"),
    [(3, 1, 1), (3, 5, 3), (3, -1, 0), (0, 2, 0)],
)
def test_insertion_index_clamps_to_tab_range(tab_count, remembered, expected):
    assert sw.insertion_index(tab_count, remembered) == expected
