[#3575](https://github.com/Motoki0705/tennis-lab/pull/3575) に追加実装を push し、`main` ベースの ready PR を更新しました。HEAD は `de34e3e117ad416677310fd0e9672ef5dceb5f02` です。

- V6 の 322 打球中 **316 打球**で、取り込み時と同じ C16 入力からエンドを解決しました。API は 314 打点と 219 着地点を返します。打点が `null` の 8 件は、エンドの曖昧さ 6 件と座標欠測 2 件です。着地点の保留理由別の件数も PR に記録しました。
- 失点内訳は勝者と終了原因がともに確定した点だけを数えます。V6 では 69 点すべてが除外数に入りました。着地判定の `unknown` は保持しています。
- `metrics generate` と API の **1,646 / 1,646 セル**で保存値・上下限・分子分母が一致しました。Python 28 件、frontend の検証、pre-commit、prepush 440 件が通りました。

新しい HEAD の CI 起動を確認しました。完了確認は親に引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}