視線角 1.013° の合成例を回帰試験に加えました。有限差分版・解析版ともに点を棄却し、解析版は `BEHIND_CAMERA` を返します。レビュー対応の回帰試験は計4ケースで、関連 pytest 63件とコミット時の Ruff・mypy が通りました。

修正コミットは `a66670d74ab4aedfa56ecc1a91a4bd8996aaf7c7` です。現在、push 前の規約試験を実行中です。成功確認後、同じ ready PR #3319 に push し、合成6,000点の結果と親の許容判断を本文に反映します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T015314Z_34b6de579db4_i3302-review-prepush"]}}