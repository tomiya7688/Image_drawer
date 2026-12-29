"""タブの内容を別窓（トップレベル）へ切り離し、タブへ戻す画面部品（F22）。

Tkはウィジェットの親を後から変えられないため、切り離しと戻しでは画面部品を作り直す。
作り直しても処理の状態は model/controller 側に残るので、作業中の生成は止まらない。
"""

from __future__ import annotations

import tkinter as tk
from collections.abc import Callable
from tkinter import ttk
from typing import Any

from image_drawer.gui import separate_window as sw

WINDOW_GEOMETRY = "420x360"


# {
#   責務: [ DetachableTab: 1つのタブを、タブ内と別窓の間で切り替える ]
#   処理: [
#     1: 画面部品を作る関数と入力の取り出し関数を覚え、タブに追加する
#     2: 切り離しでは入力を取り出し、別窓に画面部品を作り直す
#     3: 戻す時も入力を取り出し、タブに画面部品を作り直す
#   ]
#   フィールド: [
#     tabs: 置き場所のNotebook,
#     tab_id: タブの識別名,
#     text: タブの見出しと別窓の題名,
#     build: 画面部品を作る関数（master, 引き継ぎ値）,
#     snapshot: 作り直す前に入力を取り出す関数（画面部品）,
#     on_change: 置き場所が変わった後に呼ぶ関数（別窓なら True）,
#     state: 置き場所の状態,
#     frame: 今の画面部品,
#     window: 別窓（タブ内の時はNone）
#   ]
#   副作用: [ 別窓の作成と破棄、Notebookのタブ追加と削除 ]
# }
class DetachableTab:
    # {
    #   責務: [ __init__: タブを作り、Notebookの末尾に追加する ]
    #   処理: [ 1: 引き継ぎ値なしで画面部品を作る 2: Notebookへ追加し、置き場所をタブ内にする ]
    #   引数: [
    #     tabs: 置き場所のNotebook,
    #     tab_id: タブの識別名,
    #     text: タブの見出し,
    #     build: 画面部品を作る関数,
    #     snapshot: 入力を取り出す関数,
    #     on_change: 置き場所が変わった後に呼ぶ関数（省略可）
    #   ]
    #   戻り値: [ なし ]
    # }
    def __init__(
        self,
        tabs: ttk.Notebook,
        tab_id: str,
        text: str,
        build: Callable[[tk.Misc, dict[str, Any] | None], ttk.Frame],
        snapshot: Callable[[ttk.Frame], dict[str, Any]],
        on_change: Callable[[bool], None] | None = None,
    ) -> None:
        self.tabs = tabs
        self.text = text
        self.build = build
        self.snapshot = snapshot
        self.on_change = on_change
        self.state = sw.TabPlacement(tab_id)
        self.window: tk.Toplevel | None = None
        self.frame = build(tabs, None)
        tabs.add(self.frame, text=text)

    # {
    #   責務: [ is_detached: 今このタブが別窓にあるかを返す ]
    #   引数: [ なし ]
    #   戻り値: [ detached: 別窓にあるか ]
    # }
    @property
    def is_detached(self) -> bool:
        return self.state.placement == sw.DETACHED

    # {
    #   責務: [ detach: タブの内容を別窓へ移す ]
    #   処理: [
    #     1: 今のタブ位置と入力を覚える
    #     2: Notebookからタブを外し、画面部品を破棄する
    #     3: 別窓を作り、戻すボタンと閉じた時の戻しを付けて、同じ処理の画面部品を作る
    #   ]
    #   引数: [ なし ]
    #   戻り値: [ なし ]
    #   エラー: [ ValueError: 既に別窓にある時（状態遷移の検査） ]
    #   副作用: [ タブの削除、別窓の作成、on_change の呼び出し ]
    # }
    def detach(self) -> None:
        index = self.tabs.index(self.frame)
        carried = self.snapshot(self.frame)
        next_state = sw.detach(self.state, index)
        window = tk.Toplevel(self.tabs.winfo_toplevel())
        try:
            window.title(f"{self.text} - Image Drawer")
            window.geometry(WINDOW_GEOMETRY)
            window.protocol("WM_DELETE_WINDOW", self.reattach)
            header = ttk.Frame(window)
            header.pack(fill="x")
            ttk.Button(header, text="タブに戻す", command=self.reattach).pack(side="right")
            frame = self.build(window, carried)
            frame.pack(fill="both", expand=True)
            self.tabs.forget(self.frame)
        except Exception:
            window.destroy()
            raise
        self.frame.destroy()
        self.window = window
        self.frame = frame
        self.state = next_state
        self._notify()

    # {
    #   責務: [ reattach: 別窓のタブの内容をNotebookへ戻す ]
    #   処理: [
    #     1: 入力を覚え、別窓の画面部品と別窓を破棄する
    #     2: 覚えた位置（収まる範囲）にタブを作り直して追加し、選択する
    #   ]
    #   引数: [ なし ]
    #   戻り値: [ なし ]
    #   副作用: [ 別窓の破棄、タブの追加、on_change の呼び出し。タブ内の時は何もしない ]
    # }
    def reattach(self) -> None:
        if not self.is_detached or self.window is None:
            return
        carried = self.snapshot(self.frame)
        index = sw.insertion_index(len(self.tabs.tabs()), self.state.index)
        next_state = sw.reattach(self.state)
        frame = self.build(self.tabs, carried)
        try:
            self.tabs.insert(index, frame, text=self.text)
        except Exception:
            frame.destroy()
            raise
        window = self.window
        self.frame = frame
        self.window = None
        self.state = next_state
        window.destroy()
        self.tabs.select(index)
        self._notify()

    # {
    #   責務: [ _notify: 置き場所の変化を利用者側へ知らせる ]
    #   処理: [ 1: on_change があれば別窓かどうかを渡して呼ぶ ]
    #   引数: [ なし ]
    #   戻り値: [ なし ]
    # }
    def _notify(self) -> None:
        if self.on_change is not None:
            self.on_change(self.is_detached)
