"""タブを別窓へ切り離す状態遷移（F22）。タブが今どこにあるかだけを決める。

Tkを使わない純粋な部分。画面の組み立ては `image_drawer/gui/detachable_tab.py` が行う。
"""

from __future__ import annotations

from dataclasses import dataclass

DOCKED = "docked"
DETACHED = "detached"


# {
#   責務: [ TabPlacement: タブの置き場所（タブ内か別窓か）と、タブ内にいた時の位置を保持する ]
#   フィールド: [
#     tab_id: タブの識別名,
#     placement: DOCKED（タブ内）かDETACHED（別窓）,
#     index: タブ内にいた時の位置（戻す時の目安）
#   ]
#   副作用: [ なし（値オブジェクト） ]
# }
@dataclass(frozen=True)
class TabPlacement:
    tab_id: str
    placement: str = DOCKED
    index: int = 0


# {
#   責務: [ detach: タブを別窓へ切り離した後の状態を返す ]
#   処理: [
#     1: 既に別窓にある時は例外にする
#     2: 元の位置を覚えたまま DETACHED の状態を返す
#   ]
#   引数: [ state: 現在の状態, index: タブ内にいた時の位置 ]
#   戻り値: [ next: 別窓の状態 ]
#   エラー: [ ValueError: 既に別窓にある時 ]
# }
def detach(state: TabPlacement, index: int) -> TabPlacement:
    if state.placement == DETACHED:
        raise ValueError(f"{state.tab_id} は既に別窓にあります")
    return TabPlacement(state.tab_id, DETACHED, index)


# {
#   責務: [ reattach: 別窓のタブをタブ内へ戻した後の状態を返す ]
#   処理: [
#     1: タブ内にある時は例外にする
#     2: 覚えた位置を保ったまま DOCKED の状態を返す
#   ]
#   引数: [ state: 現在の状態 ]
#   戻り値: [ next: タブ内の状態 ]
#   エラー: [ ValueError: タブ内にある時 ]
# }
def reattach(state: TabPlacement) -> TabPlacement:
    if state.placement != DETACHED:
        raise ValueError(f"{state.tab_id} はタブ内にあります")
    return TabPlacement(state.tab_id, DOCKED, state.index)


# {
#   責務: [ insertion_index: タブを戻す位置を、現在のタブ数の範囲内に収める ]
#   処理: [ 1: 覚えた位置を 0 以上 タブ数以下に丸める ]
#   引数: [ tab_count: 今のタブ数, remembered: 別窓へ出す前の位置 ]
#   戻り値: [ index: 挿入する位置 ]
# }
def insertion_index(tab_count: int, remembered: int) -> int:
    return max(0, min(remembered, tab_count))
