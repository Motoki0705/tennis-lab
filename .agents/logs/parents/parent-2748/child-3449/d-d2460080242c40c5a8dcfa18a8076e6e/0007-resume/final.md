C15の継続ジョブは、SHA-256の転記ミスにより計算・DB書き込み前に停止しました。保存済み記録は承認時のハッシュと一致し、DBにはC21の照合スコープ1件だけが残っていました。

承認済みのハッシュを再開コードに固定し、回帰テスト5件とpre-commitが通過しました。起動時エラーに対して認められた1回の再投入を `20261203T180721Z_b63d32f06fd5_c23-c15-database-parity-retry` として登録しました。既消費425秒を6時間枠に算入し、失敗と再投入をREADMEに記録しました。HEADは `ddde1b83bdeee13882fbad55224284a1a37c926e` です。 [README](https://github.com/Motoki0705/tennis-lab/blob/ddde1b83bdeee13882fbad55224284a1a37c926e/knowledge/runs/run-i3449-sequence-error-propagation/README.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T180721Z_b63d32f06fd5_c23-c15-database-parity-retry"]}}