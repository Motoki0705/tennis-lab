[#3575](https://github.com/Motoki0705/tennis-lab/pull/3575) のベースを `main` に変更し、追加実装を `de34e3e117ad416677310fd0e9672ef5dceb5f02` にコミットしました。

- V6 の 322 打球中、固定 C16 を根拠に **316 打球のエンド**を解決しました。API は 314 打点と 219 着地点を返します。打点が `null` の 8 件は、エンドが曖昧な 6 件と座標欠測 2 件です。
- 失点内訳は勝者と終了原因がともに確定した点だけを集計します。V6 の 69 点は除外数に入りました。着地判定の `unknown` も保持します。
- `metrics generate` の **1,646 / 1,646 セル**で保存値・上下限・分子分母が一致しました。Python 28 件、frontend の `npm test`・型検査・lint・デモビルド・起動時検査、pre-commit が通りました。

追加コミットの prepush を実行中です。成功後に同じ PR へ push し、根拠別の件数と検証結果を PR 本文に反映します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T085457Z_ecdffc0acc8d_tennis-web-c16-prepush"]}}