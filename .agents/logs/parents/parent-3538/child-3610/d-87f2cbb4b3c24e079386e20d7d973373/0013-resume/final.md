重複クリップの S4 打点サイドが食い違う試行を保留し、サーブ行で結果が未確定の試行は同じ理由で集計の分母から外すよう修正しました。レットとフォルトが競合する場合は、片方にレット注釈があっても保留します。

ローカル HEAD `f830c110229ed2edc106c157348b710f1e832ac7` で単体・契約149件と pre-commit が通過しました。PostgreSQL 結合テスト、固定 V6 照合、prepush の成功を確認してから、同じ PR #3632 へ push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T165737Z_9e7f48b86648_postgres-3610-round2","20261205T165737Z_a619c2a679a8_v6-3610-round2","20261205T165738Z_686c5b092871_prepush-3610-round2"]}}