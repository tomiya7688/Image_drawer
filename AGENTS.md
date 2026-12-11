# 共有エージェントコンテキスト

Codex・Claude・ChatGPT・Copilot共通の**リンクポータル**です。全文は複製しません。今回の作業に合う1〜2文書だけを開いてください。

1. **開始時**: 最新を取り込み、オープンPRを先に処理し、Issueは優先度順に進めます。→[共同作業ルール](docs/kadoka-codex/collaboration_workflow.md)
2. **設計が先**: 設計書に該当する節が無い作業は、実装せず設計PRを先に出します。→[実装マップ](docs/developers/implementation_map.md)
3. **何を読むか**: 作業ごとの設計書・実装先・テストは、実装マップの経路表にあります。コードの探索は[参照表](.agents/skills/image-drawer-context/SKILL.md)から。
4. **書き方**: [コーディング規約](docs/kadoka-codex/coding_conventions.md)の対象の節だけを読みます。
5. **確認**: PR前に `python scripts/check_local.py` と `python scripts/unit_gate.py check` を実行します。→[ローカル確認](docs/developers/local_checks.md)
5a. **作業単位**: 設計→実装→評価→PRを1単位（目安5000行）で回します。スキル`tomiya-unit-of-work`を使います。→[作業単位の進め方](docs/developers/design_unit_of_work.md)
6. **方針**: [実装計画](docs/kadoka/implementation_plan.md)、入力契約は[training_input_v1.json](docs/developers/training_input_v1.json)。
7. **制約**: 既存の未コミット変更を保持します。モデル・個人画像・生成物はGit管理外です→[保存場所](data/README.md)。説明は日本語が正本です→[言語方針](docs/developers/language_policy.md)。
8. **報告**: 現在のコード・差分・実行結果を根拠にし、確認済みと未確認を分けます。

## 保守

入口・参照先を変えたら `python scripts/check_agent_context.py` で行数・容量・リンクを確認します。Claudeの入口は [CLAUDE.md](CLAUDE.md)、Copilotの入口は [.github/copilot-instructions.md](.github/copilot-instructions.md) です。自動読込のない環境では、依頼文でこのファイルを指定してください。

## サブエージェントの使い方

- 方針の正本: `~/.claude/CLAUDE.md` の「サブエージェントは全体の使用量が減るなら積極的に使ってよい」。
- 広範囲のファイル検索・コード調査、長いログやテスト出力・差分の要約、複数ファイルの棚卸しは、読み取り専用のサブエージェントに分け、結論だけを受け取る。
- 数回のツール呼び出しで済む作業、同じファイルを複数のエージェントが同時に編集する作業は、サブエージェントに分けない。
- サブエージェントから別のサブエージェントを起動しない（入れ子禁止）。
- 返ってきた結果は、重要な点だけ主担当が原典で確認する。


## サブエージェントのモデル配分
<!-- model-tier -->

- この節は、担当の使い分けに関する他の記述より優先する。
- haiku（`implementer`、基本）: 通常の実装・レビュー・調査。ファイル数が多いだけの作業も haiku。
- sonnet（`implementer-sonnet`）: 複雑な設計や判断。haiku が同じ作業で2回失敗した場合。
- opus（`implementer-opus`）: 特に専門的な作業や特に複雑な設計。
- 使用量を抑える: 実装以外は直接の1〜2回の操作で済むならサブエージェントを起動しない。同じ調査を重ねて頼まない。依頼文は対象と返答の上限を絞る。
- このプロジェクトの基準: 定型（既存手法の組み合わせや試行の繰り返し）。呼び出し回数の目安 haiku 95 / sonnet 5 / opus 0。既に設計した手法の実装・実験の繰り返し・文書の追加は haiku。sonnet は手法を新しく決める時と haiku が2回失敗した時だけ。opus は利用者が指示した場合だけ。
