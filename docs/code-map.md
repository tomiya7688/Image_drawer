# ソースコードと文書の対応表

## 要約

- 目的: どのコードが、どの設計書・検証記録・テストに対応するかを1か所で引けるようにします。
- 状態: 運用中（この表を作った以降に触れたコードから載せます）
- 最終確認日: 2026-12-06
- 関連: [設計書の目次](README.md)、[検証のポータル](verification/README.md)

## 使い方

コードを足したら、同じ作業で表に行を足します。パッケージ全体の読み方は[ソースコードガイド](developers/source_code_guide.md)にあります。

## 対応表

| ソース | 役割 | 設計書 | 検証記録 | テスト |
| --- | --- | --- | --- | --- |
| `scripts/validate_rewards.py` | 文章と絵の一致の採点器を実画像で検定する | [報酬の設計](developers/design_reward.md) | [採点器の検定](verification/2026-12-04-reward-validation.md) | `tests/test_validate_rewards.py` |
| `scripts/measure_iteration.py` | 学習1反復の時間と内訳、まとめ描きの比較を測る | [規模の引き上げ](developers/design_scale_up.md) | [S-1の基準](verification/2026-12-05-s1-baseline.md) | `tests/test_measure_iteration.py` |
| `image_drawer/training/integrity.py` | 試行を基準エンジンで再生して検査する | [規模の引き上げ](developers/design_scale_up.md) | [内訳](verification/2026-12-06-s1-replay-breakdown.md)、[複数プロセス化](verification/2026-12-06-s1-replay-parallel.md) | `tests/training/test_rollout.py` |
| `image_drawer/drawing/engine.py`（`_composite`） | 画素が変わらない間は白背景への合成を再利用する | [規模の引き上げ](developers/design_scale_up.md) | [S-1a](verification/2026-12-06-s1a-composite-cache.md) | `tests/test_engine_composite_cache.py` |
| `image_drawer/prompting/wildcard_prompts.py`、`scripts/measure_wildcard_prompts.py` | ワイルドカードから学習用の文章（タグ列）を大量に作る | [練習による上達](developers/design_practice_learning.md) | [ワイルドカード由来の文章](verification/2026-12-06-wildcard-prompts.md) | `tests/test_wildcard_prompts.py` |
| `scripts/measure_resolution.py` | 同じActionを大きいキャンバスで再生して差を測る | [規模の引き上げ](developers/design_scale_up.md) | [S-0](verification/2026-12-04-s0-resolution.md) | `tests/test_measure_resolution.py` |
| `image_drawer/evaluation/openclip_quality.py` | OpenCLIPで画像の品質を相対評価する | [得点集合](developers/score_sets.md) | [GPU実行](verification/2026-12-05-openclip-gpu.md) | `tests/test_openclip_device.py` |
| `image_drawer/teacher/build.py`、`image_drawer/gui/teacher_build.py`、`scripts/build_teacher_dataset.py` | 教師データの一括生成（停止・再開・版・JSON API・GUIタブ・CLI）。スクリプトは `build.main` を呼ぶ薄いラッパー | [教師データの一括生成](developers/design_teacher_dataset_build.md)、[規模の引き上げ](developers/design_scale_up.md) | [並列生成](verification/2026-12-06-teacher-dataset-parallel.md) | `tests/test_teacher_build.py`, `tests/test_teacher_build_gui.py`, `tests/test_build_teacher_dataset.py`, `tests/test_build_teacher_preempt.py` |
| `image_drawer/prompting/dataset_pipeline.py`、`prompt_composer.py` | 登録済みDatasetをタグ→Caption→プロンプトの3パスで作り直す | [3パス前処理](developers/dataset_preprocessing_text_encoder_v1.md) | 未実施（実モデル） | `tests/test_three_pass_preprocessing.py`、`tests/test_prompt_composer.py` |
| `image_drawer/prompting/text_condition.py`、`text_encoder_registry.py` | SentenceTransformer系の文章特徴とCPUフォールバック（Policyには未接続） | [3パス前処理](developers/dataset_preprocessing_text_encoder_v1.md) | 未実施（実モデル） | `tests/test_text_condition_fallback.py` |
