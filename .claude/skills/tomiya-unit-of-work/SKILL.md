---
name: tomiya-unit-of-work
description: 1回の作業単位を、選定・設計・実装・評価・PR・マージまで一度に回す。「次」や作業の依頼で使う。更新量の目安は5000行で、関連する小さな作業は目安の中でまとめる。
---

# 作業単位の進め方

依頼: $ARGUMENTS（無ければ、現在の目標に沿う次の単位）

設計の根拠は [作業単位の進め方](../../../docs/developers/design_unit_of_work.md)、共同作業のルールは [共同作業ルール](../../../docs/kadoka-codex/collaboration_workflow.md) です。この手順を読めば、他の文書を探す必要はありません。

## 0. 原則

- 1単位は1つの目的。更新量（追加＋削除）の目安は**5000行**、上限は**1万行**。
- 「次」と言われたら、確認せずに、現在の目標に沿う単位を最後まで進めます（設計→実装→評価→PR→マージ）。
- 判断待ちで止まらず、既存の設計書と安全側の既定値で進めます。破壊的操作・課金・秘密の変更・CIの迂回だけは確認します。
- 測っていないことは「改善した」と書きません。

## 1. 開始

1. `git fetch origin --prune` し、`main` を取り込む。作業ブランチは `ccr-d676b7df-2nn9mi`（指示のブランチ）を使う。
2. `git status` で未コミットの変更を確認する。他者の変更は捨てない。
3. オープン中のPRを確認する: `gh api repos/tomiya7688/Image_drawer/pulls`。自分のPRがあれば、先にそれを完了させる（[共同作業ルール 3.1](../../../docs/kadoka-codex/collaboration_workflow.md)）。
4. `python scripts/unit_gate.py budget` で、今の差分の大きさを見る。

## 2. 選定（目安5000行に合わせる）

1. 候補: [実装マップ](../../../docs/developers/implementation_map.md) の5節の「部分」「未実装」、設計書の「未確認事項」、利用者の依頼。
2. 先行作業（依存する設計・実装）が未完なら、先に選ぶ。
3. 同じパッケージの作業は、1つの単位にまとめる（既存部分の改良と次の機能など）。
4. 見積もりが5000行を超えるなら、目的ごとに分けて、1つ目だけを今回の単位にする。
5. 目安に余りがあれば、関連する小さな作業を同じ単位へ足す。足す前に、足した後の見積もりを5000行以内にする。

## 3. 設計（設計ゲート）

1. 該当する設計書の節があるかを確認する。無ければ、[design-doc](../design-doc/SKILL.md) の手順で、先に設計を書く。
2. 設計書に、受け入れテストの名前（関数名レベル）を書く。
3. 固定契約（名前・署名・データ形式）を変えるなら、設計だけのPRを先に作り、マージしてから実装する。
4. 設計だけのPRは、実装と同じ手順（確認→PR→CI→マージ）で進める。

## 4. 実装

1. 受け入れテストを先に書く（失敗することを確認する）。
2. 実装する。[コーディング規約](../../../docs/kadoka-codex/coding_conventions.md) と、宣言直前のJSON風コメント（[json-like-comment](../json-like-comment/SKILL.md)）に従う。コメントは日本語。
3. パッケージの境界（[実装マップ 2節](../../../docs/developers/implementation_map.md)）を越えない。
4. 設計書を、同じ差分で更新する。実装と食い違う記述を残さない。

## 5. 評価

| 段階 | いつ | 方法 | 記録先 |
| --- | --- | --- | --- |
| L1 単体 | 必ず | `python scripts/check_local.py` | PR本文 |
| L2 測定 | 忠実度・速度・品質に関わる変更 | 変更前後を同じ入力・同じseedで測る。例: `scripts/measure_teacher.py --side 128 --n 10 --semantic`、`scripts/sweep_training.py` | 設計書の「評価」の節（条件・基準・結果の表） |
| L3 学習の主張 | 学習が成功したと言う場合 | GPUでのM1〜M6。クラウドでは実行しない | 利用者のPCの結果を待つ。クラウドでは「未確認」 |

- 基準（変更前）を先に測ります。
- 測定の結果は、設計書の「評価」の節に、条件（件数・解像度・seed・コマンド）と一緒に書きます。

## 6. 確認と報告の準備

1. `python scripts/check_local.py` が全て PASS（またはSKIPで理由あり）。
2. `python scripts/unit_gate.py check` が終了コード0。WARN（目安超え）は、PR本文に理由を書く。
3. 実行していない確認は、理由と共に「未確認」として書く。

## 7. PR（作成は依頼・標準の手順に従う）

1. PR本文は [PRテンプレート](../../../.github/pull_request_template.md) に従う。対応する設計書の節、評価の結果、確認していない範囲を書く。
2. 作成は `gh api -X POST repos/tomiya7688/Image_drawer/pulls`（REST）。`gh pr`（GraphQL）は使わない。
3. クラウドでは外部レビュー（`review_run.ps1`）を起動できないため、`scripts/pr_flow.py --no-review-reason "クラウドでは外部レビューを起動できない"` の形で理由を残す。
4. 文末に次の行を入れる（モデル名は書かない）:

   ```
   🤖 Generated with [Claude Code](https://claude.com/claude-code)

   https://claude.ai/code/session_01XBdQUL5e5PAYpakNz7vfEp
   ```

## 8. CIとマージ

1. `gh api repos/tomiya7688/Image_drawer/commits/<sha>/check-runs` でCIを確認する。失敗は原因を直して同じブランチへ追加する。CIの設定を緩めない。
2. CIが成功し、競合がなければ、REST でマージする: `gh api -X PUT repos/tomiya7688/Image_drawer/pulls/<番号>/merge -f merge_method=merge`。
3. マージ後、`git merge --ff-only origin/main` で作業ブランチを揃え、`git push origin ccr-d676b7df-2nn9mi`。
4. PRの購読は、マージで自動解除されます。

## 9. 次へ

- 利用者が「次」と言い、目安に残りがあれば、2の選定へ戻る。
- 残りが無い、またはCIが直らない、判断が要る（固定契約・公開API・大きな依存）場合は、そこで止めて報告する。
- 報告は、PR・CI結果・実行したテスト・未確認・次の候補、の順に短く書く。

## 注意

- 同じ確認を繰り返すだけの返答をしない。新しい結果が出るまで、同じ報告を重ねない。
- 他のエージェントや他ブランチのPRと衝突する変更は、読んで自分の単位へ統合する。他者の変更を捨てない。
- 秘密情報・個人の画像・モデルの重み・生成物をコミットしない（[保存場所](../../../data/README.md)）。
