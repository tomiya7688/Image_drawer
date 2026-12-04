# ソースコードと文書の対応表

## 要約

- 目的: どのコードが、どの設計書・検証記録・テストに対応するかを1か所で引けるようにします。
- 状態: 運用中（この表を作った以降に触れたコードから載せます）
- 最終確認日: 2026-12-04
- 関連: [設計書の目次](README.md)、[検証のポータル](verification/README.md)

## 使い方

コードを足したら、同じ作業で表に行を足します。パッケージ全体の読み方は[ソースコードガイド](developers/source_code_guide.md)にあります。

## 対応表

| ソース | 役割 | 設計書 | 検証記録 | テスト |
| --- | --- | --- | --- | --- |
| `scripts/measure_resolution.py` | 同じActionを大きいキャンバスで再生して差を測る | [規模の引き上げ](developers/design_scale_up.md) | [S-0](verification/2026-12-04-s0-resolution.md) | `tests/test_measure_resolution.py` |
