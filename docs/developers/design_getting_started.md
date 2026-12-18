# 初回の手順（最初の1枚まで）の設計

> **対象読者:** 利用者向け手順書を保守する人と、初回の導線を変える開発者
>
> **目的:** プログラムを書いたことがない利用者が、1つの平易な手順書に従うだけで最初の1枚の絵まで到達できるようにする。
>
> **状態:** 実装済み（手順書 `docs/users/getting_started.md` を実行して確認）。利用者の対応は [user_personas.md](../kadoka/user_personas.md) の F41。
>
> **最終確認日:** 2026-12-18
>
> **関連:** [導入前の環境確認（preflight）](design_preflight.md)、[文章だけから描く](../users/draw.md)、[利用者向け手順書](../users/getting_started.md)

## 1. 要約

- 利用者は [利用者向け手順書](../users/getting_started.md) だけを読めば、最初の1枚まで進める。
- 手順は、環境確認（preflight）、モデルの確認、画像フォルダの確認、1枚の作成、出力の確認の5段階。
- 各段階で、失敗時の対応を手順書の中に書く。直し方の本文は preflight の表示に任せ、手順書は表示の読み方だけを書く。
- 最初の1枚は、モデルを置かなくても作れる（`random-legal-v1`、学習していない試し用の方策）。

## 2. 問題

- 利用者は、Python・pip・ターミナル・モデルの置き場所を前提知識として持っていないことがある。
- 既存の `getting_started.md` は、現在の機能一覧だった。「何をどの順で打つか」が書かれていなかった。
- 失敗時に、どのコマンドの何を見ればよいか分からない。

## 3. 目標

- 手順は1つの文書で完結し、1手順に1つの行動だけを書く。
- 手順に書くコマンドとパスは、実行して終了コードを確かめたものだけにする。
- 失敗時は、preflight の表示（`→` の後の直し方）を読むよう案内する。
- 利用者の個人情報や実在のアカウント名を書かない。

## 4. 範囲

| 含む | 含まない |
| --- | --- |
| 環境確認、モデルの指定の仕方、画像フォルダの確認、1枚の作成、出力の場所 | 画像の学習、Datasetの登録（後の手順へのリンクだけ） |
| 失敗時の終了コードの意味（0・1・2） | 画面（GUI）の操作手順。GUIの操作は自動で確かめていない |
| Windowsのターミナルの開き方 | Linux・macOSの手順 |

## 5. 構成

```mermaid
flowchart TD
    A[docs/users/getting_started.md 手順書] --> B[python -m image_drawer.preflight 環境確認]
    A --> C[python -m image_drawer.preflight --model-dir 任意]
    A --> D[python -m image_drawer.preflight --image-dir 画像確認]
    A --> E[python -m image_drawer.inference.cli 1枚作成]
    E --> F[出力フォルダ image.png episode.json attempts.json]
    B -. NG の直し方 .-> A
```

- 手順書の入口は `docs/users/README.md` から辿れる。
- 開発者向けの入口は `docs/developers/README.md` の「コードレビューから入る」の項目から、この設計書へ辿れる。
- 手順書の各コマンドは、リポジトリのルートで `python -m ...` として実行する（パッケージを `pip install` しなくても動く）。

## 6. 採用案と理由

- **`python -m` で起動する案を採る。** `image-drawer-draw` などの入口は、`pip install -e` をしないと PATH に無い。手順を1段減らすため、`python -m` を書く。
- **出力先を `data/` の下にする。** `data/*` は Git の管理外（`.gitignore`）。利用者が作った絵が、コミット対象に入らないようにする。
- **失敗時は終了コードで分ける。** 0 は成功、1 は未完成（`draft.json` が残る）、2 は実行できない（引数・出力先）。手順書はこの3つだけを説明する。
- **モデルは最初の1枚に必須にしない。** `random-legal-v1` は配布物に含まれ、モデルの取得は自動ではない。

## 7. 代替案

- **GUIで案内する案:** 画面の操作は自動で確かめていないため、採らない。
- **`pip install -e ".[train]"` を先に書く案:** 依存の導入は利用者の環境で失敗しやすい。最初の手順では preflight の結果に任せる。依存が不足していれば、preflight の直し方に従って入れてもらう。

## 8. テスト

| 確認 | 方法 | 結果（2026-12-18） |
| --- | --- | --- |
| 環境確認が成功する | `python -m image_drawer.preflight` | 終了コード 0 |
| 必須が無い時は失敗する | `python -m image_drawer.preflight --model-dir <存在しない>` | 終了コード 1、`[NG]` と直し方を表示 |
| 画像フォルダの確認 | `--image-dir data/my-images`（画像1枚あり） | 終了コード 0 |
| 画像が無い時の失敗 | 画像の無いフォルダを指定 | 終了コード 1 |
| 1枚作成 | `python -m image_drawer.inference.cli --prompt ... --policy random-legal-v1 --out-dir data/first-picture --seed 7` | 終了コード 0、`image.png`（32×32、RGBA）ほか2ファイル |
| 出力先が空でない時 | 同じ `--out-dir` で再実行 | 終了コード 2、`OutputConflictError` |
| 未完成の時 | `--max-actions 1` | 終了コード 1、`draft.json` と `image.png` |
| 上限を増やす | `--max-actions 2000` | 終了コード 0 |
| GUIの起動確認 | `python -m image_drawer.gui --check` | 終了コード 0（画面の操作は未確認） |

- 実行後に作ったフォルダ（`data/` の下）は削除した。
- 手順書の文章の確認は、リポジトリの検査（`scripts/check_local.py` など）で行う。

## 9. 制約

- 手順書は Windows の表記（`cmd`・PowerShell）を前提とする。
- 絵の出来は評価していない。手順書には「試し用」と書き、品質を約束しない。
- preflight は外部通信をしない。手順書も外部のサービスへ案内しない。
- 利用者の画像・モデル・個人情報を手順書の例に含めない。例は `data/my-images` などの仮の名前にする。

## 10. 未決事項

- Linux・macOS の手順を書くか。
- `image-drawer-draw` を PATH に入れる導入手順（`pip install -e ".[train]"`）を、手順書の既定にするか。
- GUI で同じ1枚を作る手順を、画面の操作を自動で確かめた後に追加するか。
- 手順書の `echo %ERRORLEVEL%`・`echo $LASTEXITCODE` の表示は、利用者の環境での確認が未実施。

## 関連

- [開発者向け文書の目次](README.md)
- [利用者向け手順書](../users/getting_started.md)
- [導入前の環境確認（preflight）](design_preflight.md)
