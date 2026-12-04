[PR #3439](https://github.com/Motoki0705/tennis-lab/pull/3439) の major 2件を修正し、`codex/parent-2748-issue-3391-primary` に push しました。PR 本文も更新済みです。完全な HEAD は `9b99be75718649cd0b98f42bc831b883b4440e49` です。

- 保存済み170条件のハッシュを照合し、全採点項目と境界統合の対照差を公開しました。強い境界統合の seed 42 では、サーブ試行番号の確定が77/78件から74/78件に減りました。
- ダブルフォルトの終了原因を隠しても、観測済みの勝者エンドと90フレームの終端を保持するよう修正しました。固定後85条件の推定出力は、計時を除いて全件一致し、状態数・辺数も一致しました。C21・C22 の取り込み後も、無劣化69本の推定出力は一致しました。

関連テスト96件と push 前の規約テスト287件が通過しました。GitHub の CI と Knowledge library は実行中です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}