# ローカル確認と整形

## 背景と目的

PR作成前に構文不正やテスト失敗を検出するため、短い検査を一つの入口へ集約します。GitHub Actionsのビルドと配布検証も引き続き実行します。

## 準備と実行方法

Python 3.11以上とGitが必要です。ルートで `python -m pip install -e ".[dev]"` を実行して開発用依存を導入してください。Ruffは `pyproject.toml` で **0.15.22** に固定しています。

PR前には次の1コマンドを実行してください。

```powershell
python scripts/check_local.py
```

この入口はorigin/mainとの共通祖先からの変更（commit済み・stage済み・未stage）と未追跡ファイルを調べます。Git管理外の生成物は読みません。変更Pythonに構文、Ruff format/checkと軽いlintを適用し、既存の文書検査と全pytestを呼びます。現在のpytestは小規模のため全件を使い、変更とテストの対応表による漏れを防ぎます。Makefileのtestと同じpytestを利用し、テスト判定を再実装しません。

`triage`は、`gh`で先に処理するPRと優先度が未設定のIssueを表示します。PRや未設定がある場合は`WARN`とし、失敗終了にはしません。`gh`を使えない場合は理由付きの`SKIP`です。同じ内容は`python scripts/check_triage.py`だけでも確認できます。

pytestの打ち切りは既定300秒です。テストが多い環境では`--test-timeout 600`、または環境変数`CHECK_LOCAL_TEST_TIMEOUT`で延ばせます。打ち切られた場合は`UNVERIFIED`になり、失敗終了します。

結果はPASS / WARN / FAIL / SKIP / UNVERIFIEDと所要時間をまとめて表示します。Python変更がない検査はSKIPになりますが、文書・pytestは実行します。テスト収集0件はpytestの失敗終了として扱います。必須検査の失敗、依存不足、起動不能、120秒タイムアウトは失敗終了します。対象探索や構文が失敗した場合は、後続の検査をSKIPとして表示して中断します。結果と未確認範囲をPR本文に記載してください。

## 作業単位の確認

1回の作業単位の更新量（目安5000行）と、設計書・評価の記録は次で確認します。

```powershell
python scripts/unit_gate.py budget   # 使った行数と、残りの目安
python scripts/unit_gate.py check    # 設計書の更新・評価の記録・上限。失敗なら終了コード1
```

手順は[作業単位の進め方](design_unit_of_work.md)と、スキル`tomiya-unit-of-work`にあります。

## 実装担当者の整形

実装後は担当するPythonだけを明示して整形し、通常の確認コマンドを再実行してください。指摘修正後も同じ手順を実行してください。

```powershell
python scripts/check_local.py --format scripts/check_local.py tests/test_check_local.py
python scripts/check_local.py
```

`--format` は明示したファイルを書き換えます。通常のチェックは自動修正・依存導入・Git操作を行いません。Ruffの除外はデータ・モデル・生成レポート・vendor・原文保持のtests/fixturesです。担当外のdirtyファイルを指定しないでください。MarkdownやYAMLは今回のPython formatterの対象外です。

## CIとの分担と制約

CIも同じ入口を比較元SHA付きで呼びます。通常利用にフラグは不要です。配布ビルド、wheel導入、画像出力smokeはCIに残します。画像素材全件、GPU、実モデル、実GUI操作はこの入口で検証しません。

origin/mainがなければfetchしてから再実行してください。チェック自体はネットワークに接続しません。pytestはルート内の.tmpへ実行ごとの専用一時フォルダを作り、終了時にその専用フォルダだけを片付けます。Git管理外のキャッシュが生じる場合があります。Windowsでsymlink権限や一時フォルダのアクセス権が不足した場合はFAILになり、成功扱いにはしません。既存の未コミット文書が容量制限を超えている場合も文書検査がFAILになります。

## 作業開始時の同期（クラウドとローカル共通）

作業開始時に、クラウドとローカルのGit状態を同じ手順で揃えます。`.claude/settings.json`のSessionStartフックが次の2つを順に実行します。

- `.claude/hooks/session-start.sh`はクラウド専用です（`CLAUDE_CODE_REMOTE=true`のときだけ動きます）。tkinterの導入、Python 3.12のvenv作成、`pip install -e ".[dev,tagger,text-encoder]"`を行います。`pyproject.toml`とこのスクリプトのハッシュが変わらない限り何もしません。
- `scripts/sync_start.py`はクラウドとローカルの両方で動きます。fetchしたうえで、未コミットの変更が無く追従だけで済む場合に限り、上流ブランチへ早送りします。分岐・未push・origin/mainとの遅れは表示だけです。reset・stash・強制push・ブランチ削除はしません。fetchに失敗しても作業は止めません。

非公開データは、受け渡しリポジトリ`data_transfar`から別途受け取ります（[画像Dataset](image_dataset.md)）。フックは受け取りません。手動で同期するときは`python scripts/sync_start.py`を実行してください。

公開モデル（e5・WD ViT-large v3・PixAI v0.9、合計約2.5GB）は起動が遅くなるためフックでは取得しません。必要なときに`python scripts/fetch_models.py`を実行してください。取得済みのファイルは再取得せず、`models/`はGit管理外です。

報酬の`text_align`・審査員・参照画像の生成は、重い依存を使うため、任意の依存に分けています。`pip install -e ".[perceptual]"`（`text_align`）、`".[judges]"`（審査員）、`".[reference]"`（参照画像の生成）で導入します。フックでは導入しません。
