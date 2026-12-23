# AI生成の表示（AI mark）の設計

> **対象読者:** Image Drawerの推論・描画の出力を実装・レビューする開発者。
>
> **目的:** 利用者が望んだときに、生成したPNGに「AIが作った画像である」ことを機械的に読める形で残し、写真と区別できるようにする。
>
> **状態:** 2026-12-18 作成（設計と実装）。2026-12-18 ユーザー指示により既定をオフへ変更し、利用者が選んだときだけ付ける（opt-in）。実装は `image_drawer/inference/png.py`。利用者の要求は [user_personas.md](../kadoka/user_personas.md) の F48（ユーザー 98: 生成物の表示義務がある人）。

## 1. 要約

- 既定では印を付けない。出力のPNGにはtEXtチャンクが入らない。
- 利用者が印を望む場合だけ、推論CLI（`image-drawer-draw`）に `--ai-mark` を付ける。その実行の出力だけに、tEXtチャンク `Description` で「AI生成画像」「ツール名 Image Drawer」「方針名 AI Generated Mark v1 (F48)」を書く。
- 画像の見た目（画素）は変えない。付けるのは表示の印だけ。
- 個人情報・ローカルのパス・アカウント名は入れない。
- 印の有無を決めるのは、生成結果をファイルに保存する箇所の引数 `ai_mark`（既定 `False`）だけ。

## 2. 範囲

| 対象 | 既定 | 有効にする方法 | 理由 |
| --- | --- | --- | --- |
| 推論CLIの `image.png` と `frame_<段階>.png`（`inference/cli.py` の `_draw` と `_replay`） | 付けない | `--ai-mark` | 利用者の選択で付ける（2026-12-18 ユーザー指示） |
| 推論結果の保存 `write_outcome`（`inference/artifacts.py`）の `image.png` | 付けない | 引数 `ai_mark=True` | 生成物の本体。CLIの `--ai-mark` はこの引数へ渡す |
| 描画ステップ（`steps/draw_episode.py`）の `image.png` | 付けない | `register_drawing_steps(..., ai_mark=True)` または `DrawEpisodeStep(..., ai_mark=True)` | パイプラインの生成物 |
| GUIの生成（`gui/app.py` の生成画面、`gui/controller.py` の `GenerationController.start`） | 既定は付けない | 画面のチェック「AI生成の印を入れる（既定はオフ）」で選ぶ。オンの時だけ `ai_mark` を渡す | 利用者が選んだ時だけ印を入れる |
| 学習データの書き出し（`dataset/png_encode.py`、`dataset/egress.py`） | 付けない | 対象外 | 学習用の画像であり、生成結果の表示ではない。メタデータを持たない方針を維持する |
| 利用者が登録した写真・参照画像 | 付けない | 対象外 | 生成物ではない |

## 3. 構成

- `image_drawer/inference/png.py`
  - `AI_MARK_TEXT`（bytes）: tEXtの中身。`Description\x00` に続く文。ASCIIだけを使う。
  - `encode_png_rgba(width, height, rgba, ai_mark=False)`: `ai_mark=True` のときだけ、IHDRの直後・IDATの前に tEXt チャンクを入れる。既定値は `False`。
- `image_drawer/inference/artifacts.py`
  - `write_outcome(outcome, out_dir, *, overwrite=False, ai_mark=False)`: `ai_mark` を `encode_png_rgba` へ渡す。
- `image_drawer/steps/draw_episode.py`
  - `DrawEpisodeStep(policies, output_dir, *, ai_mark=False)` と `ReplayEpisodeStep(output_dir, *, ai_mark=False)` を持つ。`register_drawing_steps(..., ai_mark=False)` も同じ引数を渡す。
  - 既定では印を付けない。
- `image_drawer/inference/cli.py`
  - `--ai-mark`（フラグ、既定なし）: 指定した実行の `image.png` と `frame_<段階>.png` に印を入れる。描画（既定の動作）と `--replay` の両方で有効。

## 4. データ

tEXtチャンクの中身（NULで区切る。Latin-1で扱える範囲に限る）。

```text
Description\0AI-generated image. Tool: Image Drawer. Policy: AI Generated Mark v1 (F48).
```

- キー `Description`: PNG仕様の既定のテキストキー1つで、画像の内容説明に使う。
- 値: AI生成であること、ツール名、方針名と版の4点だけ。

## 5. キーの選定理由

- `Software` は、画像を編集・書き出しした編集ソフト名で上書きされやすい。「生成された」という事実を表すには不向き。
- `Description` は、画像の内容についての説明を書く欄。AI生成であるという説明をここに置く。
- 同じ情報を複数のキーに分けて書くと、読む側ごとに食い違いが生じるため、1チャンクに限る。
- iTXt（UTF-8）は使わない。tEXt（Latin-1）で足りるので、ASCIIだけで書く。日本語の説明は本文のこの文書で扱う。

## 6. 既定をオフにした理由

- 2026-12-18のユーザー指示で、印は既定でオフとし、利用者が望むときだけ付けると決まった。
- 印を付けるかは利用者の選択に任せる。既定で付けると、付けたくない利用者の出力を変えてしまうため。
- 印を付ける実行は、CLIの `--ai-mark` か、関数の `ai_mark=True` で明示する。

## 7. 処理の流れ

1. 推論・描画が画素（RGBA8）を得る。
2. 保存箇所が `encode_png_rgba(..., ai_mark=<利用者の指定>)` を呼ぶ。指定がなければ `False`。
3. 関数は `ai_mark` が真のときだけ、IHDRの直後に tEXt（`Description`）を書く。続けてIDATとIENDを書く。
4. 保存は既存の `write_atomic` で行う。

復号（`decode_png_rgba`）は tEXt を読まず無視する。そのため、既存の復号・再生検証（`--expect-image`、RGBA sha256 の照合）は、印の有無にかかわらず変わらない。

## 8. テスト

`tests/test_ai_mark.py`で次を確認する。

- `ai_mark=True` のPNGに tEXt チャンクがあり、キーが `Description`、値が `AI_MARK_TEXT` の内容と一致する。
- `ai_mark=True` のPNGも `decode_png_rgba` で元の画素に戻る。
- `ai_mark` を指定しない（既定）の出力は、tEXtを含まず、画素が従来どおり一致する。
- `write_outcome` の既定出力は印を含まず、`ai_mark=True` で印が入る。
- CLIは既定で印を入れず、`--ai-mark` を付けた実行（描画と再生）だけ印が入る。画素のSHA256は両者で一致する。
- DRAW_EPISODE Stepは既定で印を入れず、`ai_mark=True` を指定したときだけ入る。
- チャンクの読み出しは `struct` と `zlib.crc32` で行い、CRCが正しいことも確認する。

`tests/test_draw_cli.py` の引数一覧の確認に `--ai-mark` を追加する。

## 9. 制約

- 印はメタデータであり、削除や改変で消える。画素の中へ透かしを入れる方式ではない。外部の検出や法的な表示義務を満たすものではない。
- 画像を再保存する外部ツールは、tEXtを消すことがある。
- 既定では印がないため、印を必要とする場合は利用者が `--ai-mark` を付ける必要がある。
- 個人情報・パス・アカウント名を入れない。値は固定文字列だけにする。

## 10. 未決事項

- C2PA（Content Credentials）などの電子署名付きの来歴情報の採用は未決。署名鍵の管理が必要なため、今回は対象外。
- GUIでは生成画面のチェックで印を選べる。既定はオフで、チェックを入れた時だけ `ai_mark=True` を `GenerationController.start` に渡す。
- 利用者向けの表示文言（日本語）は未決。本文書の英語の値は機械可読な固定文字列として扱う。
