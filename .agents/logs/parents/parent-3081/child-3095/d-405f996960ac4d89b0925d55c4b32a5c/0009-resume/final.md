LSF `3457` は開始時の Drive 同期で `drive_unwritable / EXIT 1` になりました。サーバーの終端記録は SSH で回収しました。実機で従来のコピーは45秒でタイムアウトし、`--no-traverse` を付けると状態 JSON まで15秒で送信でき、読み戻しも一致しました。 [#3095](https://github.com/Motoki0705/tennis-lab/issues/3095)

チェックサム照合を維持して運用記録のコピーに `--no-traverse` を加え、ready PR にしました。HEAD は `6bababef793abd89f2af3798a96c2a5d0f3891cd` です。対象テスト29件、pre-commit、push 前規約テスト120件が成功しました。 [PR #3268](https://github.com/Motoki0705/tennis-lab/pull/3268)

同じ推論版・入力・ボール方式で LSF `3458` を再投入しました。1スロットで `RUN`、投入時の Drive 同期は成功し、サーバー側は `preflight` です。WSL は共有キューで順番待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T135914Z_c058fe64af2a_e2e-3095-meiji-drive-sync-recover"]}}