"""生成(G2)とDataset登録(G3)の状態遷移。画面ライブラリをimportせず、CLIと同じサービス関数を呼ぶ。"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from image_drawer.inference.artifacts import OutputConflictError, check_out_dir, write_outcome
from image_drawer.inference.policy import PolicyError, PolicyRegistry
from image_drawer.gui.notify import notify_completion
from image_drawer.inference.session import DrawOutcome, DrawRequest, generate_episode


@dataclass(frozen=True)
class GenerationIdle:
    pass


@dataclass(frozen=True)
class Generating:
    accepted_actions: int = 0
    stage_id: str | None = None


@dataclass(frozen=True)
class GenerationComplete:
    episode_path: Path
    policy_trained: bool


@dataclass(frozen=True)
class GenerationDraft:
    reason: str
    draft_path: Path
    policy_trained: bool


@dataclass(frozen=True)
class GenerationFailed:
    reason: str


GenerationState = (
    GenerationIdle | Generating | GenerationComplete | GenerationDraft | GenerationFailed
)
LOGGER = logging.getLogger(__name__)
FAILURES = (PolicyError, OutputConflictError, OSError, ValueError)


# {
#   責務: [
#     GenerationController: Idle -> Generating -> Complete/Draft/Failed の遷移だけを行う。
#     生成は別スレッドでserviceを呼び、画面部品には触れない。結果はキュー経由でpoll()が取り込む
#   ]
#   フィールド: [ service: 生成関数（既定はCLI・Stepと同じgenerate_episode） ]
# }
class GenerationController:
    def __init__(
        self,
        policies: PolicyRegistry,
        *,
        service: Callable[..., DrawOutcome] = generate_episode,
    ) -> None:
        self.policies = policies
        self.service = service
        self.state: GenerationState = GenerationIdle()
        self._cancel = threading.Event()
        self._messages: queue.Queue[tuple[Any, ...]] = queue.Queue()
        self._thread: threading.Thread | None = None

    # {
    #   責務: [ start: 生成を開始する。Generating中は何もしない ]
    #   引数: [
    #     request: 生成条件,
    #     out_dir: 保存先,
    #     overwrite: 既存の出力を上書きするか（既定はしない）,
    #     ai_mark: 利用者がAI生成の印を選んだか（既定はオフ。真のときだけimage.pngに印を入れる）
    #   ]
    #   戻り値: [ started: 開始したか ]
    # }
    def start(
        self,
        request: DrawRequest,
        out_dir: Path,
        *,
        overwrite: bool = False,
        ai_mark: bool = False,
    ) -> bool:
        if isinstance(self.state, Generating):
            return False
        self._cancel = threading.Event()
        self._messages = queue.Queue()
        self.state = Generating()
        self._thread = threading.Thread(
            target=self._work,
            args=(request, Path(out_dir), overwrite, ai_mark, self._cancel, self._messages),
            daemon=True,
        )
        self._thread.start()
        return True

    # {
    #   責務: [ _work: 別スレッドで生成して保存し、結果または失敗をキューへ送る ]
    #   引数: [ request: 生成条件, out_dir: 保存先, overwrite: 上書きするか, ai_mark: AI生成の印を入れるか,
    #     cancel: 停止要求のイベント, messages: 画面へ送る通知キュー ]
    #   戻り値: [ ]
    # }
    def _work(self, request, out_dir, overwrite, ai_mark, cancel, messages) -> None:
        def on_progress(result, controller) -> None:
            if result.accepted:
                messages.put(("progress", controller.accepted_action_count, controller.stage_id))

        try:
            check_out_dir(out_dir, overwrite)
            outcome = self.service(request, self.policies, cancel=cancel, on_progress=on_progress)
            # 印は利用者の選択だけで入れる。既定の False では従来どおり印を入れない
            written = write_outcome(outcome, out_dir, overwrite=overwrite, ai_mark=ai_mark)
        except FAILURES as error:
            messages.put(("failed", str(error)))
        except Exception as error:  # 想定外でもワーカーを黙って死なせず、失敗として通知する
            LOGGER.exception("生成ワーカーで想定外の例外")
            messages.put(("failed", f"想定外のエラー: {type(error).__name__}: {error}"))
        else:
            messages.put(("done", outcome, written))

    def stop(self) -> None:
        if isinstance(self.state, Generating):
            self._cancel.set()

    def wait(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # {
    #   責務: [ poll: ワーカーからの通知を取り込み、状態を更新する（画面スレッドから呼ぶ）。完了へ移った時だけ完了を知らせる ]
    #   処理: [
    #     1: キューの通知を順に取り込む
    #     2: done を受けたら GenerationComplete へ移し、notify_completion を1回呼ぶ（失敗は記録のみで状態を変えない）
    #     3: Draft・Failed への移行では知らせない
    #   ]
    #   戻り値: [ state: 取り込み後の状態 ]
    # }
    def poll(self) -> GenerationState:
        while True:
            try:
                kind, *rest = self._messages.get_nowait()
            except queue.Empty:
                return self.state
            if not isinstance(self.state, Generating):
                continue
            if kind == "progress":
                self.state = Generating(rest[0], rest[1])
            elif kind == "failed":
                self.state = GenerationFailed(rest[0])
            else:
                outcome, written = rest
                trained = bool(outcome.policy["policy_trained"])
                if written.episode_path is not None:
                    self.state = GenerationComplete(written.episode_path, trained)
                    self._notify_done(outcome.accepted_actions)
                else:
                    self.state = GenerationDraft(outcome.reason, written.draft_path, trained)

    # {
    #   責務: [ _notify_done: 完了を知らせる通知を1回呼ぶ。通知の失敗で状態を変えない ]
    #   引数: [ count: 生成できた行動の件数 ]
    #   戻り値: [ ]
    #   エラー: [ 通知の例外は記録のみで握りつぶす ]
    # }
    def _notify_done(self, count: int) -> None:
        try:
            notify_completion(count)
        except Exception:  # 通知は補助。完了結果を失わない
            LOGGER.exception("完了通知で想定外の例外")

    # {
    #   責務: [ reset: Complete/Draft/FailedからIdleへ戻る（生成中は戻れない） ]
    # }
    def reset(self) -> None:
        if not isinstance(self.state, Generating):
            self.state = GenerationIdle()
