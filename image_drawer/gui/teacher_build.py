"""教師描画画面。開始・停止・状態確認を行う。描画の実体は image_drawer.teacher.build で、CLIと同じ関数を呼ぶ。

停止は保存先の control-<実行ID>.json に書く。開始時の保存先を覚え、欄を書き換えても開始した実行へ停止が届く。CLIから止めた場合も、この画面の表示は状態ファイルから読むため一致する。
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from image_drawer.storage import report
from image_drawer.teacher import build

# 保存先が広すぎるかの判定に使うプロジェクトのルート
PROJECT_ROOT = Path(__file__).resolve().parents[2]


# {
#   責務: [ TeacherBuildModel: 描画の開始・停止・状態の読み取りを、GUIから独立して行う ]
#   処理: [ 1: 開始は受理（ロックと実行IDの確定）を同期で行い、描画は別スレッドで行う 2: 進捗と結果はキューへ積み、画面が取り出す 3: 停止は開始時の保存先と実行IDへ書く ]
#   フィールド: [ events: 画面へ渡す進捗・結果のキュー, thread: 実行中のスレッド（無ければNone）, run_out: 開始した実行の保存先（無ければNone）, run_id: 開始した実行のID（無ければNone）, last_error: 直近の開始失敗の理由（無ければNone）, remember: 開始した保存先を覚える関数（無ければNone）, remember_list: 開始した一覧ファイルを覚える関数（無ければNone） ]
# }
class TeacherBuildModel:
    # {
    #   責務: [ __init__: 実行の状態を空にする ]
    #   処理: [ 1: キューと実行の状態を用意する 2: 保存先と一覧ファイルを覚える関数を持つ ]
    #   引数: [ remember: 開始した保存先を受け取る関数（省略時は覚えない）, remember_list: 開始した一覧ファイルを受け取る関数（省略時は覚えない） ]
    #   戻り値: [ なし ]
    # }
    def __init__(
        self,
        remember: Callable[[Path], None] | None = None,
        remember_list: Callable[[Path], None] | None = None,
    ) -> None:
        self.remember = remember
        self.remember_list = remember_list
        self.events: queue.Queue[dict[str, Any]] = queue.Queue()
        self.thread: threading.Thread | None = None
        self.run_out: Path | None = None
        self.run_id: str | None = None
        self.last_error: str | None = None

    # {
    #   責務: [ running: 描画が実行中かを返す ]
    #   戻り値: [ running: 実行中ならTrue ]
    # }
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    # {
    #   責務: [ start: 描画を開始する。実行中なら何もしない ]
    #   処理: [
    #     1: 実行中かを確かめる 2: 画像一覧を読む 3: begin_run で排他ロックと実行IDを同期で確定し、開始時の保存先を覚える
    #     4: 別スレッドで、保存先の途中ファイルの片付けを1回終えてから finish_run を呼び、結果をキューへ積む 5: スレッドを起動できなければ abort_run で状態を error にしてロックを外す 6: 開始できた保存先を remember へ、一覧ファイルを remember_list へ渡す
    #   ]
    #   引数: [ list_file: 画像パスの一覧, out: 保存先, side: 解像度, workers: 同時実行数 ]
    #   戻り値: [ started: 開始したらTrue。実行中・一覧を読めない・保存先を使えない・スレッドを起動できない時はFalse（理由は last_error。実行中なら None） ]
    #   副作用: [ 保存先へ画像ごとのJSON・状態・失敗一覧を書く。開始できた時は保存先の途中ファイルと止まったロックを削除する（選んだ一覧ファイルは除く） ]
    #   エラー: [ RuntimeError: 同じ保存先で別の実行が動いている ]
    # }
    def start(self, list_file: Path, out: Path, side: int, workers: int) -> bool:
        self.last_error = None
        if self.running():
            return False
        try:
            paths = build._read_list(list_file)
        except OSError as exc:
            self.last_error = f"一覧を読めません: {exc}"
            self.events.put({"event": "error", "message": self.last_error})
            return False
        # 前の実行の残りイベントを、新しい実行の表示へ混ぜないため空にする
        while not self.events.empty():
            self.events.get_nowait()
        # 目印は開始の記録（state.json）を書く前に1回だけ確かめる。書いた後では、どの保存先も目印があるように見えるため
        marked = report.has_teacher_marker(out)
        try:
            handle = build.begin_run(paths, side, out, workers, 0)
        except OSError as exc:
            self.last_error = f"保存先を使えません: {exc}"
            self.events.put({"event": "error", "message": self.last_error})
            return False

        # {
        #   責務: [ work: 途中ファイルを片付けてから、受理済みの実行を描画する ]
        #   処理: [ 1: 開始前に確かめた目印の有無と一覧ファイルの除外を指定して _clean_output を呼ぶ 2: finish_run を呼び、結果をキューへ積む ]
        #   引数: [ なし ]
        #   戻り値: [ なし ]
        # }
        def work() -> None:
            self._clean_output(out, list_file, marked)
            try:
                code = build.finish_run(handle, self.events.put)
                self.events.put({"event": "finished", "code": code})
            except Exception as exc:  # 画面を落とさず、理由を表示へ渡す
                self.events.put({"event": "error", "message": f"{type(exc).__name__}: {exc}"})

        thread = threading.Thread(target=work, name="teacher-build", daemon=True)
        try:
            thread.start()
        except Exception as exc:  # 起動に失敗した受理済みの実行を running のまま残さない
            build.abort_run(handle, exc)
            self.last_error = f"描画を開始できません: {type(exc).__name__}: {exc}"
            self.events.put({"event": "error", "message": self.last_error})
            return False
        self.thread = thread
        self.run_out = out
        self.run_id = handle.run_id
        if self.remember is not None:
            self.remember(out)
        if self.remember_list is not None:
            self.remember_list(list_file)
        return True

    # {
    #   責務: [ _clean_output: 保存先の途中ファイルを、起動時と同じ安全規則で片付けて終わるまで待つ ]
    #   処理: [ 1: list_file を除外に、開始前に確かめた目印の有無を指定して共通の start_cleanup_thread を呼ぶ 2: 開始できたら終わるまで待つ 3: 例外はログに1行残して描画を続ける ]
    #   引数: [ out: 開始した実行の保存先, list_file: 片付けから外す、選んだ一覧ファイル, marked: begin_run の前に確かめた目印の有無（今の state.json は見ない） ]
    #   戻り値: [ なし ]
    #   補足: [ 描画スレッドで描画の前に待つ。片付けが run.lock を読んでいる間に描画の終了がロックを消すと、Windowsでは消せずに残るため ]
    # }
    def _clean_output(self, out: Path, list_file: Path, marked: bool) -> None:
        try:
            cleaner = report.start_cleanup_thread(
                out, PROJECT_ROOT, exclude=(list_file,), marked=marked
            )
            if cleaner is not None:
                cleaner.join()
        except Exception as error:  # 片付けの失敗で描画を止めない
            logging.getLogger(__name__).warning(
                "自動の片付けに失敗しました: %s", type(error).__name__
            )

    # {
    #   責務: [ target_out: 停止・状態の対象の保存先を返す。実行中は開始時の保存先、そうでなければ指定の保存先 ]
    #   引数: [ fallback: 実行中でない時に使う保存先（画面の入力欄の値など。無ければNone） ]
    #   戻り値: [ out: 対象の保存先。決められなければNone ]
    # }
    def target_out(self, fallback: Path | None) -> Path | None:
        if self.running() and self.run_out is not None:
            return self.run_out
        return fallback

    # {
    #   責務: [ stop: 描画に停止を要求する（保存済みは残る）。実行中なら開始時の保存先と実行IDへ書く ]
    #   引数: [ out: 実行中でない時の保存先 ]
    #   戻り値: [ なし ]
    #   副作用: [ 保存先へ control-<実行ID>.json を書く（実行中は開始時に得た実行IDに固定し、state.json を読み直さない） ]
    # }
    def stop(self, out: Path | None = None) -> None:
        target = self.target_out(out)
        if target is None:
            raise ValueError("保存先がありません")
        run_id = self.run_id if self.running() and self.run_out is not None else None
        build.request_stop(target, run_id)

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
        if started:
            self.message.set("開始しました")
        else:
            self.message.set(self.model.last_error or "実行中です")

    # {
    #   責務: [ stop: 描画に停止を要求する。実行中は開始時の保存先へ、そうでなければ入力欄の保存先へ書く ]
    #   戻り値: [ なし ]
    # }
    def stop(self) -> None:
        field = Path(self.out_var.get()) if self.out_var.get() else None
        target = self.model.target_out(field)  # 実行中は開始時の保存先（欄の現在値ではない）
        if target is None:
            self.message.set("保存先を指定してください")
            return
        try:
            self.model.stop(target)
        except OSError as exc:
            self.message.set(f"停止を要求できませんでした: {exc}")
            return
        self.message.set("停止を要求しました（実行中の画像を終えてから止まります）")

    # {
    #   責務: [ refresh: 保存先の状態を表示へ反映する ]
    #   戻り値: [ なし ]
    # }
    def refresh(self) -> None:
        target = self.model.target_out(Path(self.out_var.get()) if self.out_var.get() else None)
        if target is None:
            return
        s = self.model.status(target)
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
