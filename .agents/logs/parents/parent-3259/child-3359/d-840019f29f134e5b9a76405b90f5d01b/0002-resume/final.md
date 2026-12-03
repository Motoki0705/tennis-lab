正式レビューの major 2件を修正し、同じブランチにpushしました。PR本文の「レビュー指摘への対応」に、対応する文と検証結果を追記しました。完全HEADは `9d488a919af3731be394414007ca1e2b3d5cffd1` です。 [PR #3362](https://github.com/Motoki0705/tennis-lab/pull/3362)

1. 共通ワーカー指示とCLIの再開文面で、委任時の分岐・再試行上限・停止条件を優先し、上限を超える再試行や宣言外の判断は `needs_parent` で返すようにしました。
2. 分岐の自律実行を既存の合意・権限・費用上限の範囲に限定し、必要な関門を証拠で確認する手順を明記しました。目的・受入条件・予算の変更は人間との再合意手順につなぎました。

回帰・リンク検査66件、規約テスト127件、pre-commitの Ruff・mypy が通過しました。既存の状態テストは、同じソース版の `tl-registry` を作業ツリーに配置して再実行しました。新HEADのCIは起動済みです。 [CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/47037879819)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}