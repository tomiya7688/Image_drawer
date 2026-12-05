> **対象読者:** 学習用の画像を登録して使う人
>
> **目的:** 完成画像のディレクトリを、学習に使えるDatasetとして登録する。

# 画像だけのDatasetを登録する

学習に必要な素材は**完成画像だけ**です。タグと説明文は、選んだ抽出器がソフトウェアで自動生成します。手描きの実演、筆圧のログ、タグ表を用意する必要はありません。

**画像枚数の実験計画**：まず10〜100枚で学習器の動作を検証し、1,000枚を初期目標にします。その後10,000枚・50,000枚・100,000枚以上の規模を段階的に試します。これらは必要枚数の保証ではありません。[開発者向けの規模別テスト仕様](../developers/training_scale_test_v1.md)で各段階のsplitと合否を定義しています。

## 準備

Pillowが必要です。リポジトリのルートで次のコマンドを実行してください。

```bash
python -m pip install -e ".[dataset]"
```

## 登録する

```bash
image-drawer-dataset register <画像のディレクトリ> --dataset <Datasetの保存先>
```

- 対象は `.png`、`.jpg`、`.jpeg`、`.webp`、`.bmp`、`.tif`、`.tiff` です。元の画像は変更しません。
- 完全に同じ画像は1件だけ登録されます。わずかな明るさの変更や再保存など、同じ作品の派生とみなせる画像は同じグループにまとめられ、train・validation・testへの分割はグループ単位で決まります。
- アニメーション、壊れたファイル、サイズ上限を超えるファイルは登録されず、結果の `errors` に理由が出ます。終了コードは1です。
- 画像は、向きと色空間をそろえたRGBのPNGとして保存されます。透明な部分は白背景に合成されます。解像度は変わりません。

## 抽出器を選ぶ

```bash
image-drawer-dataset extractors
image-drawer-dataset register <画像のディレクトリ> --dataset <保存先> --tagger <タグ抽出器のid> --captioner <説明文抽出器のid>
```

タグ抽出器と説明文抽出器は別々に選べます。既定の `color-layout-tags` と `color-layout-caption` は、モデルを使わず、画素から主な色と向きだけを取り出す基本の抽出器です。精度の高い抽出器ではありません。タグ抽出を使いたくない場合は、`--tagger none` を指定してください。この場合、学習用の文章は説明文だけから作られます。**これは従来のDataset登録用CLIの互換機能であり、CaptionとTaggerの両方を要求する新しい学習前処理の受け入れ条件には合格しません。**抽出器を変えて再登録すると、画像ごとに再抽出され、Datasetは別の学習条件として扱われます。同じ設定で再登録すると、キャッシュを使います。

文章を作れなかった画像（学習用の文章が空）は、登録は残りますが、学習の対象から外れます。`manifest.json` の `quality_issues` に理由が残ります。文章やタグを手で用意する必要はありません。

## 外部モデルを使う抽出器の設定

高精度なモデルで説明文とタグを作るには、[設定例](preprocessor_settings.example.json)を元にした設定JSONを `--extractor-settings` で渡します。設定にはモデルの接続先、説明文とタグの試行順（`caption_chain`、`tag_chain`）、検証モデルなどを書きます。モデルの導入と起動は各自の環境で行います。

```bash
image-drawer-dataset register <画像のディレクトリ> --dataset <保存先> --extractor-settings my-settings.json
```

`--tagger`と`--captioner`を指定しなければ、設定の抽出器（`prompting:caption:<profile_id>`、`prompting:tags:<profile_id>`）が使われます。説明文は短文・標準文・詳細文が作られ、学習用の文は標準文です。タグは文へ追記されず、別に保存されます（rating・作品名・画風・metaは文に使われません）。学習時に文の長さを変える場合は、`iter_samples`の`variant_seed`を指定します（短文40%・標準文40%・詳細文20%）。選ばれたモデル、失敗の記録、検証の結果は`manifest.json`の`extraction_trace`に残ります。通信が失敗した画像は登録され、`quality_issues`に`extractor_failed`が記録されます。この結果はキャッシュされず、次の登録で再試行されます。

### アプリ内のTaggerでタグを作る

PixAI Tagger v0.9とWD ViT-large v3は、サーバーを起動せずアプリ内で動かせます。画像は外部へ送られません。重みのONNXと`selected_tags.csv`は、リポジトリへ含めず`models/taggers/pixai-v0.9/`と`models/taggers/wd-vit-large-v3/`に置きます。置き場所は環境変数`IMAGE_DRAWER_TAGGER_DIR`でも変えられます。取得は自動では行いません。

```bash
pip install "image-drawer[tagger]"
image-drawer-dataset register <画像のディレクトリ> --dataset <保存先> --extractor-settings docs/users/tagger_local_settings.example.json
```

[設定例](tagger_local_settings.example.json)の`"tag_merge": true`は、2つのTaggerの結果を重複なしで1つにまとめます。PixAIのアンダーバー区切り（`white_background`）とWDの空白区切り（`white background`）は同じタグとして扱い、確信度が高い方を残します。省略すると、順番に試して最初に成功した結果だけを使います。

### タグの区分とprompt

アプリ内Taggerなど、区分つきのタグを返す抽出器を使うと、学習用promptはタグを区分ごとの見出しで並べます（PromptBuilder v3）。区分は、人物・髪・顔・年齢・体格・服装・表情・ポーズ・構図・カメラ・建物・背景・状況・絵柄です。語彙が多いため、区分は語の一致で決める規則（`tag_taxonomy.py`）で分け、どれにも当たらないタグは「その他」に入れます。1つの区分から入れるのは確信度の高い順に4個まで、「その他」は3個までです。署名や透かしなどの付帯タグ（meta）はpromptに入れません。

例: `…の画像。人物: 1girl, solo。髪: black hair。顔: red eyes。服装: school uniform。表情: smile。ポーズ: standing。構図: full body。背景: grass。絵柄: monochrome。その他: book`

### 既定では画像は外部へ送られません

`localhost`、`127.0.0.1`、`::1`以外のホストへ画像を送る場合は、次の**三つがすべて**必要です。どれかが欠けると、画像を送らずに停止します。

1. **Datasetの設定**: `<保存先>/dataset_config.json` に `{"external_upload": "allowed"}` を書く（手で作成します。無い場合は禁止です）。
2. **プロバイダの設定**: 設定JSONの各プロバイダに `"data_egress": "external"` と `"allowed_hosts": ["<ホスト名>"]` を書く。`api_key_env`（環境変数の名前）も必要で、環境変数が未設定または空なら匿名では送信せず停止します。`"auth": "none"`はlocalhostのプロバイダだけに指定できます。
3. **実行時の許可**: `register` に `--allow-external-upload` を付ける。設定ファイルだけでは送信しません。

`localhost`宛でも、別のホストへ転送するプロキシの場合は `"data_egress": "external"` を宣言してください。転送の有無は検出できないため、設定した人の責任です。

送信前に`--dry-run`を付けると、送信先のホスト名、モデルID、送る枚数、総バイト数を表示するだけで、何も送らず何も書き込みません。送信のたびに、日時・送信先・モデルID・画像のSHA-256・バイト数・状態が`<保存先>/egress.jsonl`へ追記されます（画像、応答本文、APIキーは記録されません）。

- 送られるもの: 向きと色空間をそろえた**メタデータなしのPNG**（8MiB以下。超える場合は縮小せず失敗にします）と、定型の指示文だけです。ファイル名、元のパス、画像ID、Dataset名、EXIFは送られません。
- 外部のホストは`https`のみです。リダイレクトは追従せず、失敗として扱います。内部ネットワークのアドレス（`10.x.x.x`、`192.168.x.x`、`169.254.x.x`、`*.internal`など）は指定できません。応答は1MiBまでで、HTTPエラーの本文は保存しません。
- APIキーは環境変数名でだけ指定します。設定JSONへの直書きはエラーです。
- 外部のモデルを使うかどうかは、画像の公開範囲・権利・プライバシーに関わる判断です。利用料金の管理は行いません。

## 内容を確認する

```bash
image-drawer-dataset show --dataset <保存先>
```

画像の件数、splitごとの件数、Datasetのハッシュ、選んだ抽出器が表示されます。`manifest.json` を手で書き換えると、読み込み時にハッシュの不一致でエラーになります。

## 制限

- 高性能なタグ付けモデルは組み込まれていません。上の「外部モデルを使う抽出器の設定」で接続するか、同じ抽出器の契約でPythonから登録してください([開発者向け文書](../developers/image_dataset.md))。
