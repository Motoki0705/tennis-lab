LSF `3451` は、専用ルートの `runs/`・`data/` とジョブ専用の一時領域が消失した後、`EXIT`・終了値 `1` になりました。消失直前と終了時のログはどちらも step `2425` です。照合した2回目の checkpoint は step `2210` の予定で、差は215更新です。checkpoint 内部の step は再開時に確かめます。Drive の最終 heartbeat は `07:00:46Z` でした。 [消失と終了の記録](https://github.com/Motoki0705/tennis-lab/issues/3093#issuecomment-7337795347)

移動先の削除は初回の90秒上限に達しました。対象を照合して削除を再実行し、片付けを完了しました。既存環境の照合も通り、再 bootstrap を LSF CPU ジョブ `3452` に投入しました。続けて同じ入力を取り直し、Drive の checkpoint から `--resume-of` で再開します。

前回の LSF `3450` の checkpoint と stdout・stderr は、3件とも Drive から WSL へ `verified=true` で回収できました。checkpoint の SHA-256 と step `3316` はサーバー側の記録と一致しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T070532Z_82635cc71271_meiji-ia-3093-recovery-completed"]}}