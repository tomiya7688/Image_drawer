# 開発者向け文書

**対象読者:** Image Drawerを実装・拡張・レビューする開発者  
**目的:** 内部設計、実装contract、コードの読み方を共有する。

## 初めて設計を読む場合

**まずは [Image Drawer 設計ガイド](start_here.md)**。txt2imgの仕組み、何が決まっているか、ブラシ・筆圧の例、何が未実装かを説明します。 **学習素材は画像のみ**。内部テキストの処理は[学習入力契約](training_input_v1.json)を参照してください。

**固定制作工程を実装する場合**：[7工程の説明](fixed_drawing_workflow_v2.md) → [StageControllerの詳細契約](stage_controller_contract_v2.md) → [各工程の画像評価](stage_reward_v2.md) の順に読みます。

**学習前のCaption/Taggerの実装者**：[CaptionとTagの独立生成・分類/整形・自由登録とN段モデル切替](prompt_extraction_v1.md) → [8GB VRAM向けのモデル起動・mmproj・逐次ロード](../users/preprocessing_local8g.md) → [画像学習仕様](image_only_learning_v1.md) → [ユーザー登録レジストリ](../../image_drawer/prompting/registry.py) の順に読みます。

**特にブラシを実装する場合**：[サイズ・不透明度・筆圧の段階表とパターン](brush_control_levels_v2.md) → [12種のブラシと高精度操作](brush_presets_v2.md) の順に読みます。

## 描画実装前の必読（この順）

1. [最上位コンセプト](../kadoka/concept.md)
2. **[画像だけで描いて学ぶ方式](image_only_learning_v1.md)**
3. **[固定制作工程：ラフ→下書き→本描き](fixed_drawing_workflow_v2.md)**
4. [制作過程の状態・行動・再生仕様 v1（旧画素再生）](drawing_process_v1.md)
5. [描画行動 v1 受け入れ試験とv2学習条件](drawing_process_acceptance.md)（[JSON Schema](schemas/drawing_episode_v1.schema.json)・[再生fixture](../../tests/fixtures/drawing_process_v1/golden_episode.json)・[境界画素fixture](../../tests/fixtures/drawing_process_v1/golden_geometry.json)）
6. [画像の登録とTag/Caption抽出の品質仕様](drawing_data_quality_v1.md)
7. [自己描画Policyの学習と精度評価](drawing_policy_accuracy_v1.md)
8. [アーキテクチャ](architecture.md)
9. [実装計画](../kadoka/implementation_plan.md)

**画像パーツの検索・合成は補助機能。画像だけを教材にAI自身が試し描きして学ぶことと取り違えないこと。**

## コードレビューから入る

- [ソースコードガイド](source_code_guide.md)
- [導入前の環境確認（preflight）](design_preflight.md)：学習・描画の前に、部品・GPU・モデル・画像フォルダを1コマンドで確かめる設計（F40）。
- [初回の手順（最初の1枚まで）](design_getting_started.md)：利用者向け手順書の目的・構成・確認結果。手順書は[利用者向け手順書](../users/getting_started.md)（F41）。
- [ディスク使用量の確認（storage report）](design_storage_report.md)：生成物・キャッシュ・一時ファイルの容量と、片付けてよい候補の一覧（削除はしない）（F38）。
- [生成物と設定の書き出し（export）](design_export.md)：選んだ画像と利用者の設定を、秘密を除いて指定フォルダへ書き出し、SHA-256のマニフェストを付ける（F17）。
- [設定の書き出しと読み込み（settings export）](design_settings_export.md)：GUIの設定を1つのJSONへ書き出し、秘密を除いて読み込んで検証する（F37）。
- [作業単位の進め方](design_unit_of_work.md)：1回の作業（選定・設計・実装・評価・PR）を目安5000行で回す手順と、`scripts/unit_gate.py`の確認。
- [利用条件の表示（F47）](design_terms.md)：利用条件とモデルのライセンスを利用者が文書で確認できる設計。利用者向けの本文は [利用条件](../users/terms.md)。
- [外部通信がないことの確認](design_offline_check.md)：通信しうるimportと呼び出しをソースから一覧し、許可リストと照合する検査（F43）。
- [入口文書の分割手順](doc_split_procedure.md)：AGENTS.md などが上限を超えた時に、情報を消さずに子文書へ移す手順。
- [品質と導線の見直し](design_quality_review.md)：現状の手抜き箇所、学習・推論ユーザーの導線、直す順序（最新）。
- [練習による上達の学習設計](design_practice_learning.md)：人が反復練習して上達する過程を学習にする設計。自作の描き順、模写・記憶・想像の段階、反復練習の予定表。
- [規模の引き上げ設計](design_scale_up.md)：玩具の規模から実用の規模へ上げる段階、処理量の実測、破綻の審査員。
- [報酬の設計](design_reward.md)：学習の段階ごとの報酬と、学習に使う前に実画像で報酬を検定する条件・測定。
- [色の粒度と許容幅](design_color_granularity.md)：色鉛筆24色の粒度で、色の指示と絵の一致をなめらかに採点する（複数色名は中間を目標）。
- [髪の部位指定](design_hair_parts.md)：前髪・後ろ髪・インナーカラー・ツートン・髪型を、部位ごとの色と塗り方として取り出す。
- [部位層の計画と色の制限](design_part_layers.md)：部位の指定を描画の層と、層ごとに許す色番号として実現する。
- [プロンプトのタグ解決](design_ja_tags.md)：日本語・英語を意味の合うDanbooru系タグへ解決する（文とタグの分離、規則、辞書、意味検索）。
- [先行研究と、人間の描き方の知識](design_prior_work_and_drawing_knowledge.md)：近い手法の整理と、描画の基本知識を制約・報酬へ落とす計画。
- [プロンプト解釈部の調査](prompt_interpreter_survey.md)：他モデルのテキスト条件付けの調査と、解釈部の強化方針。
- [AI生成の表示（AI mark）](design_ai_mark.md)：生成PNGにAI生成であることを示すtEXtを入れる設計（F48）。
- [完了通知（F23）](design_completion_notice.md)：生成完了時に完了音を鳴らす設計（F23）。
- [別窓（F22）](design_separate_window.md)：生成タブを別窓へ切り離し、タブへ戻す設計（F22）。
- [画像数の目安（F05）](design_image_count_hint.md)：画像の枚数から計画値への到達を示す設計。
- [既存コードと設計の整合監査](design_audit.md)：再利用できる機能、直す契約、未実装の一覧（S0当時の記録）。

## 設計

- [固定制作工程（ラフ→下書き→本描き）の仕様](fixed_drawing_workflow_v2.md)
- [画像だけで描いて学ぶ仕様](image_only_learning_v1.md)
- [画像のみのDataset（実装）](image_dataset.md)：登録、抽出器の契約、target隔離。
- [定番ブラシ12種の独自プリセット・高精度ペンサンプル仕様（v2）](brush_presets_v2.md)
- [ブラシ設定の機械可読な正本](brush_presets_v2.json)
- [固定段階表・筆圧パターンの機械可読な正本](brush_control_levels_v2.json)

- [アーキテクチャ](architecture.md)
- [Workflow DSL](workflow_dsl.md)
- [GUI実装仕様](gui.md)
- [学習と評価](training_and_evaluation.md)
- [Dataset3パス→TextEncoder→描画学習の境界と自動オフロード](dataset_preprocessing_text_encoder_v1.md)
- [画像数・分割・seed・Caption拒否率のテスト計画](training_scale_test_v1.md)（[機械可読契約](training_scale_test_v1.json)）
- [評価結果の保存形式](score_sets.md)
- [汎化評価プロトコル（S5）](design_evaluation_protocol.md)と[報告書スキーマ](schemas/eval_report_v1.schema.json)
- [MVP範囲](mvp.md)

## AI / 探索

- [先行研究（2026-09時点の参考資料・非正本）](prior_art_and_research.md)
- [Workflow Search仕様](workflow_search.md)

## Part Bank

- [Part Bank仕様](part_bank.md)
- [Part Bank v0実装仕様](part_bank_v0.md)

## 開発運用

- [言語運用方針](language_policy.md)

プロジェクト全体の方向性や実装優先順位は [Kadoka向け文書](../kadoka/) を参照してください。

## 開発開始

描画・学習に関わる実装では、最初に**画像-only学習・固定制作工程と受け入れ条件**を読んでください。その後 [ソースコードガイド](source_code_guide.md) と対象Issueに対応するtestを確認してください。

基本的なlocal確認:

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m build
```

実装順・優先順位は [Kadoka向けの実装計画](../kadoka/implementation_plan.md) が正本です。
