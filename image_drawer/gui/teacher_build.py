"""教師描画画面。開始・停止・状態確認を行う。描画の実体は image_drawer.teacher.build で、CLIと同じ関数を呼ぶ。

停止は保存先の control.json に書く。CLIから止めた場合も、この画面の表示は状態ファイルから読むため一致する。
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any

from image_drawer.teacher import build


# {
#   責務: [ TeacherBuildModel: 描画の開始・停止・状態の読み取りを、GUIから独立して行う ]
#   処理: [ 1: 開始は別スレッドで execute を呼ぶ 2: 進捗と結果はキューへ積み、画面が取り出す 3: 停止は control.json に書く ]
#   フィールド: [ events: 画面へ渡す進捗・結果のキュー, thread: 実行中のスレッド（無ければNone） ]
# }
class TeacherBuildModel:
    def __init__(self) -> None:
        self.events: queue.Queue[dict[str, Any]] = queue.Queue()
        self.thread: threading.Thread | None = None

    # {
    #   責務: [ running: 描画が実行中かを返す ]
    #   戻り値: [ running: 実行中ならTrue ]
    # }
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    # {
    #   責務: [ start: 描画を別スレッドで開始する。実行中なら何もしない ]
    #   処理: [ 1: 実行中かを確かめる 2: 画像一覧を読み、execute を別スレッドで呼ぶ 3: 結果をキューへ積む ]
    #   引数: [ list_file: 画像パスの一覧, out: 保存先, side: 解像度, workers: 同時実行数 ]
    #   戻り値: [ started: 開始したらTrue ]
    #   副作用: [ 保存先へ画像ごとのJSON・状態・失敗一覧を書く ]
    # }
    def start(self, list_file: Path, out: Path, side: int, workers: int) -> bool:
        if self.running():
            return False
        try:
            paths = build._read_list(list_file)
        except OSError as exc:
            self.events.put({"event": "error", "message": f"一覧を読めません: {exc}"})
            return False
        # 前の実行の残りイベントを、新しい実行の表示へ混ぜないため空にする
        while not self.events.empty():
            self.events.get_nowait()

        def work() -> None:
            try:
                code = build.execute(paths, side, out, workers, 0, self.events.put)
                self.events.put({"event": "finished", "code": code})
            except Exception as exc:  # 画面を落とさず、理由を表示へ渡す
                self.events.put({"event": "error", "message": f"{type(exc).__name__}: {exc}"})

        self.thread = threading.Thread(target=work, name="teacher-build", daemon=True)
        self.thread.start()
        return True

    # {
    #   責務: [ stop: 実行中の描画に停止を要求する（保存済みは残る） ]
    #   引数: [ out: 保存先 ]
    #   戻り値: [ なし ]
    #   副作用: [ 保存先へ control.json を書く ]
    # }
    def stop(self, out: Path) -> None:
        build.request_stop(out)

    # {
    #   責務: [ status: 保存先の状態（件数・停止要求・実行の状態）を返す ]
    #   引数: [ out: 保存先 ]
    #   戻り値: [ status: build.status の結果 ]
    # }
    def status(self, out: Path) -> dict[str, Any]:
        return build.status(out)


# {
#   責務: [ TeacherBuildView: 教師描画画面（入力欄・開始・停止・状態と進捗の表示） ]
#   処理: [ 1: 入力を読んで model を操作する 2: 定期的にキューを取り出して表示する ]
# }
class TeacherBuildView:
    def __init__(self, master: Any, model: TeacherBuildModel) -> None:
        from tkinter import StringVar, ttk

        self.model = model
        self.frame = ttk.Frame(master)
        self.list_var = StringVar()
        self.out_var = StringVar()
        self.side_var = StringVar(value="128")
        self.workers_var = StringVar(value="1")
        self.message = StringVar(value="")
        form = ttk.Frame(self.frame)
        form.pack(fill="x", padx=8, pady=8)
        for row, (label, var) in enumerate(
            [
                ("画像一覧", self.list_var),
                ("保存先", self.out_var),
                ("解像度", self.side_var),
                ("同時実行数", self.workers_var),
            ]
        ):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w")
            ttk.Entry(form, textvariable=var, width=60).grid(row=row, column=1, sticky="we")
        buttons = ttk.Frame(self.frame)
        buttons.pack(fill="x", padx=8)
        ttk.Button(buttons, text="開始（再開）", command=self.start).pack(side="left")
        ttk.Button(buttons, text="停止", command=self.stop).pack(side="left")
        ttk.Button(buttons, text="状態を更新", command=self.refresh).pack(side="left")
        ttk.Label(self.frame, textvariable=self.message).pack(anchor="w", padx=8, pady=8)
        self.frame.after(500, self._poll)

    # {
    #   責務: [ start: 入力を読んで描画を開始する ]
    #   処理: [ 1: 入力を検査する 2: model.start を呼ぶ ]
    #   戻り値: [ なし ]
    # }
    def start(self) -> None:
        if not self.list_var.get() or not self.out_var.get():
            self.message.set("画像一覧と保存先を指定してください")
            return
        try:
            side = int(self.side_var.get() or 128)
            workers = int(self.workers_var.get() or 1)
        except ValueError:
            self.message.set("解像度と同時実行数は整数で指定してください")
            return
        try:
            started = self.model.start(
                Path(self.list_var.get()), Path(self.out_var.get()), side, workers
            )
        except RuntimeError as exc:  # 別の実行が保存先を使用中
            self.message.set(str(exc))
            return
        self.message.set("開始しました" if started else "実行中です")

    # {
    #   責務: [ stop: 実行中の描画に停止を要求する ]
    #   戻り値: [ なし ]
    # }
    def stop(self) -> None:
        if not self.out_var.get():
            self.message.set("保存先を指定してください")
            return
        try:
            self.model.stop(Path(self.out_var.get()))
        except OSError as exc:
            self.message.set(f"停止を要求できませんでした: {exc}")
            return
        self.message.set("停止を要求しました（実行中の画像を終えてから止まります）")

    # {
    #   責務: [ refresh: 保存先の状態を表示へ反映する ]
    #   戻り値: [ なし ]
    # }
    def refresh(self) -> None:
        if not self.out_var.get():
            return
        s = self.model.status(Path(self.out_var.get()))
        self.message.set(
            f"{s['state']}: 完了 {s['made']} / 失敗 {s['failed']} / 停止要求 {s['stop_requested']}"
        )

    # {
    #   責務: [ _poll: キューの進捗・結果を取り出して表示する（定期的に自分を呼び直す） ]
    #   戻り値: [ なし ]
    # }
    def _poll(self) -> None:
        while True:
            try:
                event = self.model.events.get_nowait()
            except queue.Empty:
                break
            if event.get("event") == "progress":
                self.message.set(f"描画中 {event['done']} / {event['total']}")
            elif event.get("event") in ("finished", "error"):
                self.message.set(f"終了: {event}")
        self.frame.after(500, self._poll)
