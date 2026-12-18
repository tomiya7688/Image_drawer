# 外部通信がないことの確認（offline check）

> **対象読者:** 通信の有無を確かめたい利用者・情報システム担当者と、通信を追加・変更する開発者
>
> **目的:** 画像や学習データが、通常の利用で外部へ送られないことを、ソースの検査で確かめられるようにする。
>
> **状態:** 2026-12-18 設計・初版。実装は `scripts/check_offline.py`。利用者の対応は [user_personas.md](../kadoka/user_personas.md) の F43。
>
> **最終確認日:** 2026-12-18
>
> **関連:** [導入前の環境確認（preflight）](design_preflight.md)、[ソースコードガイド](source_code_guide.md)

## 1. 要約

- `python scripts/check_offline.py` は `image_drawer/` 配下のPythonソースを読み、通信に使えるimportと呼び出しを行番号つきで一覧する。
- 許可リスト `docs/developers/offline_allowlist.txt` に「パス 理由」を書いたファイルの検出だけを許可として扱う。
- 未許可の検出が1件でもあれば終了コード 1、無ければ 0。入力の誤り（理由の無い許可行、対象フォルダの無いこと、構文エラー）は 2。
- アプリの動作は変えない。検査は読み取りだけを行い、通信もしない。

## 2. 問題

利用者（制作会社、学習データを扱う担当者）は、画像が外部へ送られていないかを確かめたい。現状は「外部へ送らない」と書かれているが、コードのどこで通信しうるかを一覧する手段がなく、通信を足す変更が入っても気づけない。

## 3. 目標

- 通信しうる箇所（import と呼び出し）を、ファイルと行番号つきで全部示す。
- 「通信しない」と決めた箇所だけが許可リストに載る状態にし、その理由を残す。
- 変更のたびにCIや手元で同じ結果を出せるよう、終了コードで判定する。

## 4. 範囲

| 対象 | 含む | 含まない |
| --- | --- | --- |
| 走査 | `image_drawer/` 配下の `*.py` | `scripts/`、`tests/`、`tools/`、配布済みの外部パッケージ |
| 検出（import） | `urllib`（`urllib.parse` を除く）、`http`、`socket`、`ssl`、`ftplib`、`smtplib`、`requests`、`httpx`、`aiohttp`、`urllib3` | 相対import（同じパッケージ内） |
| 検出（呼び出し） | `urlopen`、`urlretrieve`、`create_connection`、`getaddrinfo`、`subprocess` 系の引数に `curl` / `wget` を含む呼び出し | 文字列の組み立てで作った命令、C拡張内部の通信 |
| 判定 | 許可リストに載った「ファイル単位」の検出を許可 | 行単位・関数単位の許可 |

`urllib.parse` は URL を文字列として分解するだけで通信しないため、検出から外します。

## 5. 構成

| 部品 | 役割 |
| --- | --- |
| `scripts/check_offline.py` | AST（構文木）で検出し、許可リストと照合して表示と終了コードを決める |
| `docs/developers/offline_allowlist.txt` | 許可するファイルと理由。1行に「パス 理由」（スラッシュ区切り、`#` はコメント） |
| `tests/test_check_offline.py` | 一時フォルダで、検出・許可・誤検出の抑止・入力エラーを確かめる |

処理の流れ:

1. 許可リストを読む（無ければ空の許可）。理由の無い行があれば終了コード 2。
2. `image_drawer/` の `*.py` を順に読み、ASTを作る。構文エラーは終了コード 2。
3. import文と呼び出し式を集め、許可リストのパスに一致するものを「許可」、それ以外を「未許可」とする。
4. 検出を行番号順に表示し、件数の集計を1行で出す。

出力の例:

```text
[未許可] image_drawer/prompting/_net.py:6 import urllib.request
集計: 対象ファイル 188 件、未許可 8 件、許可済み 0 件
```

## 6. テスト

`tests/test_check_offline.py` が次を確かめます。

- 一時フォルダに `urllib` を import するモジュールを作ると、未許可として報告され、終了コード 1 になる。
- 同じモジュールを許可リストに理由つきで載せると、終了コード 0 になる。
- `urllib.parse` だけの利用と相対importは、終了コード 0 になる。
- `subprocess.run(['curl', ...])` が検出される。
- 理由の無い許可行は、終了コード 2 になる。
- 通信系モジュール名が import として検出される。

実行: `python -m pytest tests/test_check_offline.py -p no:cacheprovider -q`

## 7. 制約

- 静的検査なので、動的に作った import 名（`importlib.import_module(変数)`）や、通信を伴う別パッケージは検出できない。見逃しを減らすため、通信系の追加は本書の検出表へ足す。
- 許可はファイル単位。1ファイルに通信と非通信が混ざると、通信側の追加を見逃す。
- 検査は「通信のおそれがある箇所」を示すだけで、実行時に実際に通信したかは示さない。実通信の確認は別の手段（ネットワークの監視など）が必要で、本書の範囲外。

## 8. 現状の検出結果（2026-12-18、このworktree）

実行日: 2026-12-18。対象 188 件のPythonファイル、未許可 8 件、許可 0 件。

| 場所 | 種類 | 内容 | 判断が必要な点 |
| --- | --- | --- | --- |
| `image_drawer/prompting/_egress_policy.py:7` | import `socket` | 数値IPアドレスの解釈（`inet_aton`）に使う | 通信はしていない。許可候補 |
| `image_drawer/prompting/_net.py:6` | import `urllib.request` | 外部への送信をリダイレクト無しで開く共通の関数 | 送信の入口。許可する場合は理由を明記 |
| `image_drawer/prompting/openai_compatible.py:9,11,102` | import `urllib.error`、`urllib.request`、呼び出し `urlopen` | 画像入力のOpenAI互換APIクライアント（ローカルのQwenと、高精度クラウドVLMに共通） | クラウドVLMを設定した時は画像が外部へ送られる。既定の設定で通信しないことを確かめる必要がある |
| `image_drawer/prompting/tagger_http.py:9,11,91` | import `urllib.error`、`urllib.request`、呼び出し `urlopen` | タグ付けのHTTPクライアント | 同上。localhost以外へ送る設定を許すかの判断が必要 |

`image_drawer/prompting/_egress_policy.py` は、送信先が localhost などの内部かを判定し、外部への送信を宣言と許可ホストで拒否する仕組みを持ちます。したがって、上の4件は「通信の入口」で、通信の可否は設定と宣言で決まります。検査結果だけでは「通信しない」と断定できません。

**未決（利用者の判断が必要）:**

- 上の4ファイルを許可リストに載せるか。載せるなら、既定の設定で外部へ送らないことを確かめる試験を先に作る必要がある。
- 外部サービスを設定できる機能を、F43の「通常の利用では通信しない」の対象に含めるか。含めないなら、既定の設定での通信の有無を実機で確かめる項目を別に作る。
- `scripts/` の `fetch_models.py`、`fetch_pixiv_ranking.py` などは利用者の操作で通信する。範囲に含めるかを決める。

## 9. 未実装・次の作業

- 許可リストへの追加は、上の未決を利用者が決めた後に行う（本書では自動で追加しない）。
- 既定の設定でのアプリの通信を、実機で監視する手順（F43の実機確認）は未実施。
