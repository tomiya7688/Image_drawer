# 完了通知（F23）の設計

> **対象読者:** Image Drawerの生成処理・画面の状態を実装・レビューする開発者。
>
> **目的:** 長い処理（生成）が終わったとき、画面を見ていなくても利用者が気づけるようにする。
>
> **状態:** 2026-12-23 作成。実装は `image_drawer/gui/notify.py` と `image_drawer/gui/controller.py`。利用者の要求は [user_personas.md](../kadoka/user_personas.md) の No.27（通知で完成を知りたい人）と F23。
>
> **最終確認日:** 2026-12-23
>
> **関連:** [設計ガイド](start_here.md)、[AI生成の表示（AI mark）](design_ai_mark.md)

## 1. 要約

- 生成が完了へ移った時に、完了音を1回鳴らす。音は `winsound.MessageBeep` だけで鳴らし、Windowsのトースト通知や新しい依存は使わない。
- 既定はオン（`NOTICE_SOUND_ENABLED = True`）。音を切る設定の仕組みは、既存の設定保存がまだ無いため未実装。
- 通知の失敗は生成結果を変えない。例外は記録だけする。
- 画面の状態行（「完成」）は既存の `app.py` が更新済み。今回の作業では `app.py` を変更しない。

## 2. 目的と範囲

| 項目 | 内容 |
|---|---|
| 目的 | 生成完了を画面の外でも気づけるようにする |
| 含む | 完了音、完了時の通知の1回呼び出し、失敗時の握りつぶし、日本語の完了文の作成 |
| 含まない | Windowsのトースト通知、音の設定画面、学習・Dataset登録の完了通知、下書き（Draft）と失敗（Failed）の通知、`app.py` の状態行の変更 |

## 3. 構成

```mermaid
flowchart LR
    W[生成ワーカー _work] -->|done| Q[messages キュー]
    Q --> P[GenerationController.poll]
    P -->|GenerationComplete へ移行| N[_notify_done]
    N --> NC[notify.notify_completion]
    NC -->|winsound.MessageBeep| S[完了音]
```

| ファイル | 役割 |
|---|---|
| `image_drawer/gui/notify.py` | 完了音・完了文（`completion_text`）・既定値 |
| `image_drawer/gui/controller.py` | `poll()` の完了移行時に `_notify_done` を1回呼ぶ |
| `tests/test_notify_completion.py` | 通知の回数、失敗時の結果、設定オフ、完了文 |

## 4. 処理の流れ

1. 生成ワーカーが成功し、`done` を積む。
2. 画面スレッドの `poll()` が `done` を取り込み、`written.episode_path` があれば `GenerationComplete` へ移る。
3. 移行の直後に `_notify_done(outcome.accepted_actions)` を1回呼ぶ。
4. `notify_completion` は設定がオン、かつWindowsのときだけ `MessageBeep` を呼ぶ。例外は記録し、偽を返す。
5. `_notify_done` は想定外の例外も握り、状態を変えない。

下書き（`GenerationDraft`）と失敗（`GenerationFailed`）では通知しない。理由は、F23の要求が「完成」の知らせであり、失敗は画面の状態行で既に示されるため。

## 5. 引数・戻り値

- `completion_text(count: int) -> str`: 「完了しました（○件）」を返す。
- `notify_completion(count: int, *, sound_enabled: bool = NOTICE_SOUND_ENABLED) -> bool`: 音を鳴らせたら `True`。設定オフ、Windows以外、失敗のときは `False`。

## 6. テスト

- 完了へ移った時に通知が1回だけ呼ばれる（`test_completion_notifies_once`）。
- 通知が例外を投げても `GenerationComplete` と出力ファイルは変わらない（`test_notify_failure_keeps_result`）。
- 失敗時は通知しない（`test_failed_generation_does_not_notify`）。
- `MessageBeep` は monkeypatch する。1回だけ呼ばれること、設定オフでは呼ばれないこと、例外時に偽を返すことを確かめる（`test_notify_completion_*`）。
- 既存の `tests/test_gui_viewmodel.py` を回帰として実行する。

実際の音が鳴ること、画面の見え方は自動テストでは確認しない（手動確認）。

## 7. 制約

- `winsound` は Windows 専用。他の OS では何もしない。
- `MessageBeep` は非同期で戻るため、画面スレッドを止めない。
- 通知は補助であり、生成の成否・保存結果に影響させない。
- 依存を増やさない（標準ライブラリのみ）。

## 8. 未決事項

- 音を切る設定の保存先（既存の設定の仕組みが入った時に `NOTICE_SOUND_ENABLED` を読む形へ移す）。
- 完了時の画面の状態行の文言を「完了しました（○件）」にするか。`app.py` は別作業が触るため、今回は変更しない。
- 下書きと失敗を通知するか。利用者の要望が出た時に決める。
