"""tkinterの画面（view）。表示と入力の受け渡しだけを行い、状態遷移はviewmodel/controllerに任せる。

自動テストで確認できるのは組み立てが例外にならないことだけで、操作や見た目は手動確認が必要。
"""

from __future__ import annotations

import base64
import logging
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Any

from image_drawer.gui import settings as gui_settings
from image_drawer.gui.controller import (
    GenerationComplete,
    GenerationController,
    GenerationDraft,
    GenerationFailed,
    Generating,
)

from image_drawer.gui.detachable_tab import DetachableTab
from image_drawer.gui.dataset_panel import (
    DatasetPanelModel,
    Registering,
    RegistrationDone,
    RegistrationFailed,
    RegistrationSummaryFailed,
)
from image_drawer.gui.viewmodel import (
    ViewerController,
    ViewerEmpty,
    ViewerLoaded,
    ViewerLoadError,
    ViewerModel,
)
from image_drawer.gui.storage_panel import StoragePanel
from image_drawer.inference.cli import default_policies
from image_drawer.inference.png import encode_png_rgba
from image_drawer.inference.policy import PolicyError, PolicyRegistry
from image_drawer.inference.session import DEFAULT_SIDE, DrawRequest
from image_drawer.storage.report import auto_cleanup, start_cleanup_thread

STATUS_LABEL = {
    "unreached": "未到達", "in_progress": "進行中", "done": "完了",
    "reviewed": "レビュー", "interrupted": "中断",
}  # fmt: skip
PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIEW_SIDE = 320
PLAY_INTERVAL_MS = 120
POLL_INTERVAL_MS = 100


# {
#   責務: [ ReplayView: Replay画面(G1)。読み取り専用で、Episodeも筆・色の選択も変更できない ]
# }
class ReplayView(ttk.Frame):
    def __init__(self, master: tk.Misc, controller: ViewerController | None = None) -> None:
        super().__init__(master)
        self.controller = controller or ViewerController()
        self._photo: tk.PhotoImage | None = None
        self._playing = False
        self._after_id: str | None = None
        self._build()

    def _build(self) -> None:
        top = ttk.Frame(self)
        top.pack(fill="x")
        ttk.Button(top, text="開く", command=self.ask_open).pack(side="left")
        self.badge = ttk.Label(top, text="")
        self.badge.pack(side="left", padx=8)
        self.draft = ttk.Label(top, text="", foreground="#b00020")
        self.draft.pack(side="left")
        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, width=VIEW_SIDE, height=VIEW_SIDE, background="#dddddd")
        self.canvas.pack(side="left")
        side = ttk.Frame(body)
        side.pack(side="left", fill="both", expand=True, padx=8)
        self.stage_labels = [ttk.Label(side, text="") for _ in range(6)]
        for label in self.stage_labels:
            label.pack(anchor="w")
        self.layers = tk.Listbox(side, height=8)
        self.layers.pack(fill="x")
        self.brush = ttk.Label(side, text="")
        self.brush.pack(anchor="w")
        controls = ttk.Frame(self)
        controls.pack(fill="x")
        ttk.Button(controls, text="◀", width=3, command=lambda: self._step(-1)).pack(side="left")
        ttk.Button(controls, text="▶", width=3, command=lambda: self._step(1)).pack(side="left")
        ttk.Button(controls, text="再生/停止", command=self.toggle_play).pack(side="left")
        self.slider = tk.Scale(controls, from_=-1, to=0, orient="horizontal", command=self._on_seek)
        self.slider.pack(side="left", fill="x", expand=True)
        self.history = tk.Listbox(self, height=8)
        self.history.pack(fill="both", expand=True)
        self.history.bind("<<ListboxSelect>>", self._on_history_select)
        self._syncing = False

    def ask_open(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Episode", "*.json")])
        if path:
            self.open_path(path)

    def open_path(self, path: str, *, policy_trained: bool | None = None) -> None:
        self._stop_play()
        self.controller.load(path, policy_trained=policy_trained)
        self.refresh(reload=True)

    def _model(self) -> ViewerModel | None:
        state = self.controller.state
        return state.model if isinstance(state, ViewerLoaded) else None

    def _step(self, delta: int) -> None:
        model = self._model()
        if model:
            model.cursor.seek_index(model.cursor.index + delta)
            self.refresh()

    def _on_seek(self, value: str) -> None:
        model = self._model()
        if model and not self._syncing:
            model.cursor.seek_index(int(value))
            self.refresh()

    def _on_history_select(self, _event: object) -> None:
        model, selected = self._model(), self.history.curselection()
        if model and selected and not self._syncing:
            model.cursor.seek(model.episode.events[selected[0]].seq)
            self.refresh()

    def _stop_play(self) -> None:
        self._playing = False
        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None

    def toggle_play(self) -> None:
        if self._playing:
            self._stop_play()
            return
        self._playing = True
        self._tick()

    def _tick(self) -> None:
        self._after_id = None
        model = self._model()
        if not self._playing or model is None or model.cursor.index >= model.cursor.last_index:
            self._stop_play()
            return
        self._step(1)
        self._after_id = self.after(PLAY_INTERVAL_MS, self._tick)

    def _clear_view(self) -> None:
        """読み込めない・空のときに、前回の表示を残さず初期表示へ戻す。"""
        self._syncing = True
        try:
            self.badge.config(text="")
            self.draft.config(text="")
            self.canvas.delete("all")
            self._photo = None
            self.history.delete(0, "end")
            self.layers.delete(0, "end")
            self.slider.config(to=0)
            self.slider.set(-1)
            self.brush.config(text="")
            for label in self.stage_labels:
                label.config(text="")
        finally:
            self._syncing = False

    def refresh(self, reload: bool = False) -> None:
        state = self.controller.state
        model = self._model()
        if isinstance(state, ViewerEmpty) or model is None:
            self._stop_play()
            self._clear_view()
            if isinstance(state, ViewerLoadError):
                self.draft.config(text=f"読み込めません: {state.reason}")
            return
        self._syncing = True
        try:
            self.badge.config(text=model.policy_badge)
            self.draft.config(text=model.draft_badge or "")
            if reload:
                self.slider.config(to=model.cursor.last_index)
                self.history.delete(0, "end")
                for row in model.action_history():
                    self.history.insert("end", f"{row.seq} {row.actor} {row.type} {row.summary}")
            self.slider.set(model.cursor.index)
            self._draw_canvas(model)
            for label, item in zip(self.stage_labels, model.stage_bar()):
                reason = f" ({item.review_reason})" if item.review_reason else ""
                label.config(text=f"{item.stage_id}: {STATUS_LABEL[item.status]}{reason}")
            self.layers.delete(0, "end")
            for row in model.layer_panel():
                mark = "表示" if row.visible else "非表示"
                self.layers.insert("end", f"{row.name} [{row.role}] {mark}")
            panel = model.brush_panel()
            self.brush.config(
                text=f"色{panel.color_id} 筆{panel.brush_id} サイズ{panel.size_level_id} "
                f"不透明度{panel.opacity_level_id} 筆圧{panel.pressure_level_id}"
            )
        finally:
            self._syncing = False

    def _draw_canvas(self, model: ViewerModel) -> None:
        image = model.canvas()
        side = max(image.width, image.height)
        png = encode_png_rgba(image.width, image.height, image.rgba)
        photo = tk.PhotoImage(data=base64.b64encode(png))
        if side > VIEW_SIDE:  # 大きい画像は整数比で縮小して表示する（画素は変えない）
            divisor = -(-side // VIEW_SIDE)
            photo, zoom = photo.subsample(divisor), 1 / divisor
        else:
            zoom = max(1, VIEW_SIDE // side)
            photo = photo.zoom(zoom)
        self._photo = photo
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._photo)
        stroke = model.cursor.last_stroke()
        if stroke:
            points = [
                coordinate
                for sample in stroke.payload["samples"]
                for coordinate in (sample["x_q8"] / 256 * zoom, sample["y_q8"] / 256 * zoom)
            ]
            if len(points) >= 4:
                self.canvas.create_line(*points, fill="#e53935", width=2)


# {
#   責務: [ GenerationView: 生成画面(G2)。入力欄・生成・停止。生成はGenerationControllerが別スレッドで行う ]
# }
class GenerationView(ttk.Frame):
    # {
    #   責務: [ __init__: 生成画面を組み立てる。別窓との往復では入力と進行中の表示を引き継ぐ ]
    #   処理: [
    #     1: 入力欄・方策・印の選択・ボタンを作る
    #     2: 引き継ぎ値があれば入力欄へ戻す
    #     3: 生成が進行中なら、この画面で進行表示を再開する
    #   ]
    #   引数: [ master: 置き場所, controller: 生成の状態を持つ控え, replay: 完成時に開く再生画面, carried: 作り直し前の入力（省略可） ]
    #   戻り値: [ なし ]
    # }
    def __init__(
        self,
        master: tk.Misc,
        controller: GenerationController,
        replay: ReplayView,
        carried: dict[str, Any] | None = None,
    ):
        super().__init__(master)
        self._poll_id = None
        self.controller = controller
        self.replay = replay
        self.entries: dict[str, tk.StringVar] = {}
        for label, default in (
            ("prompt", ""), ("seed", "0"), ("max_actions", "1000"), ("out_dir", "out/gui"),
        ):  # fmt: skip
            row = ttk.Frame(self)
            row.pack(fill="x")
            ttk.Label(row, text=label, width=12).pack(side="left")
            self.entries[label] = tk.StringVar(value=default)
            ttk.Entry(row, textvariable=self.entries[label]).pack(
                side="left", fill="x", expand=True
            )
        row = ttk.Frame(self)
        row.pack(fill="x")
        ttk.Label(row, text="policy", width=12).pack(side="left")
        ids = [entry["policy_id"] for entry in controller.policies.describe()]
        self.policy = tk.StringVar(value=ids[0] if ids else "")
        ttk.Combobox(row, textvariable=self.policy, values=ids, state="readonly").pack(side="left")
        # 利用者がオンにした時だけ、生成したPNGにAI生成の印を入れる（既定はオフ）
        self.ai_mark = tk.BooleanVar(value=False)
        ttk.Checkbutton(self, text="AI生成の印を入れる（既定はオフ）", variable=self.ai_mark).pack(
            anchor="w"
        )
        buttons = ttk.Frame(self)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="生成", command=self.generate).pack(side="left")
        ttk.Button(buttons, text="停止", command=controller.stop).pack(side="left")
        self.status = ttk.Label(self, text="待機中")
        self.status.pack(anchor="w")
        if carried is not None:
            self._restore(carried)
        # 作り直す前の画面の進行表示は止まるので、進行中ならこの画面で再開する
        if isinstance(controller.state, Generating):
            self._poll_id = self.after(POLL_INTERVAL_MS, self._poll)

    # {
    #   責務: [ snapshot: 作り直しに備えて入力と表示を取り出す ]
    #   処理: [ 1: 入力欄・方策・印・状態行の値を辞書にまとめる ]
    #   引数: [ なし ]
    #   戻り値: [ carried: 引き継ぎ値 ]
    # }
    def snapshot(self) -> dict[str, Any]:
        return {
            "entries": {label: var.get() for label, var in self.entries.items()},
            "policy": self.policy.get(),
            "ai_mark": self.ai_mark.get(),
            "status": str(self.status.cget("text")),
        }

    # {
    #   責務: [ _restore: 引き継ぎ値を画面へ戻す ]
    #   処理: [ 1: 入力欄・方策・印・状態行へ値を入れる ]
    #   引数: [ carried: snapshot が返した値 ]
    #   戻り値: [ なし ]
    # }
    def _restore(self, carried: dict[str, Any]) -> None:
        for label, value in carried.get("entries", {}).items():
            if label in self.entries:
                self.entries[label].set(value)
        self.policy.set(carried.get("policy", self.policy.get()))
        self.ai_mark.set(bool(carried.get("ai_mark", False)))
        self.status.config(text=carried.get("status", "待機中"))

    def generate(self) -> None:
        try:
            loaded = self.controller.policies.resolve(self.policy.get())
            side = loaded.canvas or (DEFAULT_SIDE, DEFAULT_SIDE)
            request = DrawRequest(
                self.entries["prompt"].get(),
                self.policy.get(),
                int(self.entries["max_actions"].get()),
                int(self.entries["seed"].get()),
                side[0],
                side[1],
            )
        except (ValueError, PolicyError) as error:
            self.status.config(text=f"実行できません: {error}")
            return
        started = self.controller.start(
            request, Path(self.entries["out_dir"].get()), ai_mark=self.ai_mark.get()
        )
        if started:
            self._poll_id = self.after(POLL_INTERVAL_MS, self._poll)

    # {
    #   責務: [ _poll: 生成の通知を取り込み、画面の状態行を更新する ]
    #   処理: [ 1: この画面が作り直されて破棄済みなら何もせず終える（通知を取り込まない） 2: 生成中なら次の確認を予約する 3: 完了・未完成・失敗は状態行と再生画面へ反映する ]
    #   引数: [ なし ]
    #   戻り値: [ なし ]
    #   副作用: [ 状態行の更新、再生画面の表示、次回の確認の予約 ]
    # }
    def destroy(self) -> None:
        if self._poll_id is not None:
            self.after_cancel(self._poll_id)
            self._poll_id = None
        super().destroy()

    def _poll(self) -> None:
        self._poll_id = None
        if not self.winfo_exists():
            return
        state = self.controller.poll()
        if isinstance(state, Generating):
            self.status.config(text=f"生成中: {state.accepted_actions}件 {state.stage_id or ''}")
            self._poll_id = self.after(POLL_INTERVAL_MS, self._poll)
        elif isinstance(state, GenerationComplete):
            self.status.config(text="完成")
            self.replay.open_path(str(state.episode_path), policy_trained=state.policy_trained)
        elif isinstance(state, GenerationDraft):
            self.status.config(text=f"未完成: {state.reason}")
            self.replay.open_path(str(state.draft_path), policy_trained=state.policy_trained)
        elif isinstance(state, GenerationFailed):
            self.status.config(text=f"実行できません: {state.reason}")


# {
#   責務: [ DatasetView: Dataset画面(G3)。画像ディレクトリと抽出器の選択だけを入力する（prompt等の手入力欄なし） ]
# }
class DatasetView(ttk.Frame):
    def __init__(self, master: tk.Misc, model: DatasetPanelModel) -> None:
        super().__init__(master)
        self.model = model
        self.vars = {name: tk.StringVar() for name in ("source", "dataset", "seed")}
        self.vars["seed"].set("0")
        for name in ("source", "dataset", "seed"):
            row = ttk.Frame(self)
            row.pack(fill="x")
            ttk.Label(row, text=name, width=12).pack(side="left")
            ttk.Entry(row, textvariable=self.vars[name]).pack(side="left", fill="x", expand=True)
        entries = model.entries()
        self.tagger = tk.StringVar(value=model.tagger_id or "")
        self.captioner = tk.StringVar(value=model.captioner_id or "")
        for label, variable, kind in (
            ("tagger", self.tagger, "tag"),
            ("captioner", self.captioner, "caption"),
        ):
            row = ttk.Frame(self)
            row.pack(fill="x")
            ttk.Label(row, text=label, width=12).pack(side="left")
            ids = [e.id for e in entries[kind]]
            ttk.Combobox(row, textvariable=variable, values=ids, state="readonly").pack(side="left")
        self.allow_external = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            self, text="外部への画像送信を今回許可する", variable=self.allow_external
        ).pack(anchor="w")
        ttk.Button(self, text="登録 / 再抽出", command=self.register).pack(anchor="w")
        self.status = ttk.Label(self, text="待機中")
        self.status.pack(anchor="w")
        self.rows = tk.Listbox(self, height=10)
        self.rows.pack(fill="both", expand=True)

    def register(self) -> None:
        try:
            self.model.select(tagger_id=self.tagger.get(), captioner_id=self.captioner.get())
            seed = int(self.vars["seed"].get())
        except (KeyError, ValueError, RuntimeError) as error:
            self.status.config(text=f"実行できません: {error}")
            return
        dataset = Path(self.vars["dataset"].get())
        notes = self.model.external_warnings() + self.model.selection_differences(dataset)
        try:
            started = self.model.start(
                Path(self.vars["source"].get()),
                dataset,
                seed=seed,
                allow_external_upload=self.allow_external.get(),
            )
        except (KeyError, ValueError, RuntimeError) as error:
            self.status.config(text=f"実行できません: {error}")
            return
        self.status.config(text=" / ".join(notes) or "登録中")
        if started:
            self.after(POLL_INTERVAL_MS, self._poll)

    def _poll(self) -> None:
        state = self.model.poll()
        if isinstance(state, Registering):
            self.after(POLL_INTERVAL_MS, self._poll)
        elif isinstance(state, RegistrationFailed):
            self.status.config(text=f"実行できません: {state.reason}")
        elif isinstance(state, RegistrationSummaryFailed):
            self.status.config(
                text=f"登録は完了（{state.report.added}件）、概要を読めません: {state.reason}"
            )
        elif isinstance(state, RegistrationDone):
            summary = state.summary
            self.status.config(
                text=f"登録{state.report.added} 重複{state.report.duplicates} "
                f"警告{summary.quality_issues} 更新されたcache_key{state.updated_cache_keys} "
                f"hash {summary.dataset_hash[:12]}"
            )
            self.status.config(text=f"{self.status.cget('text')} / {summary.count_guidance}")
            self.rows.delete(0, "end")
            for row in summary.rows:
                self.rows.insert("end", f"{row.image_id} [{row.split}] {row.training_prompt}")


# {
#   責務: [ _teacher_tab_frame: 教師描画タブを作る。依存(numpy等)が無い時はNoneを返し、理由をログに出す ]
#   処理: [ 1: 教師描画モジュールを実行時に読み込む 2: 読めなければ理由をログへ書き、タブを作らない 3: 読めた時だけ保存先と一覧ファイルを覚える設定をつないで画面を作る ]
#   引数: [ tabs: タブを置くNotebook ]
#   戻り値: [ frame: 教師描画タブの枠。無効ならNone ]
#   副作用: [ 無効時はログへ警告を書く ]
# }
def _teacher_tab_frame(tabs: ttk.Notebook) -> ttk.Frame | None:
    try:
        from image_drawer.gui.teacher_build import TeacherBuildModel, TeacherBuildView
    except ImportError as error:
        logging.getLogger(__name__).warning("教師描画タブを無効にしました: %s", error)
        return None
    model = TeacherBuildModel(
        remember=lambda out: gui_settings.save_teacher_out(gui_settings.SETTINGS_PATH, out),
        remember_list=lambda path: gui_settings.save_teacher_list(gui_settings.SETTINGS_PATH, path),
    )
    return TeacherBuildView(tabs, model).frame


# {
#   責務: [ build_main_window: ウィンドウとタブ（Replay・生成・Dataset・教師描画）を組み立て、Replay画面を返す ]
#   処理: [ 1: 切り替え用の並びを上に置く 2: Replayを必ず置く 3: 生成は別窓へ切り離せるタブとして置く 4: Datasetを置く 5: 教師描画は依存が揃う時だけ置く ]
#   引数: [ root: ウィンドウ, policies: 生成に使う方策の登録（省略時は既定） ]
#   戻り値: [ replay: Replay画面 ]
#   副作用: [ 生成タブの切り離し・戻しボタンを作る ]
# }
def build_main_window(root: tk.Tk, policies: PolicyRegistry | None = None) -> ReplayView:
    root.title("Image Drawer")
    bar = ttk.Frame(root)
    bar.pack(fill="x")
    tabs = ttk.Notebook(root)
    tabs.pack(fill="both", expand=True)
    replay = ReplayView(tabs)
    tabs.add(replay, text="Replay")
    registry = policies if policies is not None else default_policies([], None)
    controller = GenerationController(registry)
    detach_button = ttk.Button(bar, text="生成を別窓で開く")

    # 別窓の表示と切り替えボタンの文言を合わせる
    def _on_change(detached: bool) -> None:
        detach_button.config(text="生成をタブに戻す" if detached else "生成を別窓で開く")

    generation_tab = DetachableTab(
        tabs,
        "generation",
        "生成",
        lambda master, carried: GenerationView(master, controller, replay, carried),
        lambda view: view.snapshot(),
        on_change=_on_change,
    )
    detach_button.config(
        command=lambda: (
            generation_tab.reattach() if generation_tab.is_detached else generation_tab.detach()
        )
    )
    detach_button.pack(side="left", padx=4, pady=2)
    tabs.add(DatasetView(tabs, DatasetPanelModel()), text="Dataset")
    # 設定タブ: 保存容量のセクション（削除はせず表示だけ）
    tabs.add(StoragePanel(tabs), text="設定")
    teacher = _teacher_tab_frame(tabs)
    if teacher is not None:
        tabs.add(teacher, text="教師描画")
    return replay


# {
#   責務: [ _start_auto_cleanup: 起動時に、覚えた保存先の途中ファイルを裏で1回片付ける ]
#   処理: [ 1: 設定に覚えた一覧ファイルを読む 2: 共通の start_cleanup_thread に、保存先・プロジェクトのルート・片付けの関数を渡し、一覧があれば除外に指定する ]
#   引数: [ teacher_out: 教師データの保存先（未指定はNone） ]
#   戻り値: [ thread: 開始したスレッド。何もしない時と開始できない時はNone ]
#   副作用: [ 保存先の中の途中ファイルと止まったロックを削除する（覚えた一覧ファイルは除く）。起動は止めない ]
# }
def _start_auto_cleanup(teacher_out: Path | None) -> threading.Thread | None:
    teacher_list = gui_settings.load_teacher_list(gui_settings.SETTINGS_PATH)
    exclude = () if teacher_list is None else (teacher_list,)
    return start_cleanup_thread(teacher_out, PROJECT_ROOT, auto_cleanup, exclude=exclude)


# {
#   責務: [ run: ウィンドウを開き、閉じるまで画面を動かす ]
#   処理: [ 1: ウィンドウを作る 2: 画面を組み立てる 3: 指定があれば開く 4: 保存先の指定が無ければ設定から読み、フォルダがあれば自動の片付けを始める 5: 画面を動かす ]
#   引数: [ open_path: 起動時に開くファイル, teacher_out: 教師データの保存先（未指定なら設定に覚えた保存先） ]
#   戻り値: [ code: 終了コード。画面を開けなければ2 ]
# }
def run(open_path: str | None = None, teacher_out: Path | None = None) -> int:
    try:
        root = tk.Tk()
    except tk.TclError as error:
        print(f"画面を開けません: {error}")
        return 2
    view = build_main_window(root)
    if open_path:
        view.open_path(open_path)
    if teacher_out is None:
        teacher_out = gui_settings.load_teacher_out(gui_settings.SETTINGS_PATH)
    _start_auto_cleanup(teacher_out)
    root.mainloop()
    return 0
