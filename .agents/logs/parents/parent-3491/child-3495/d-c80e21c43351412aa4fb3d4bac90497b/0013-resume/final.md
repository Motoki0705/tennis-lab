E012 と同じ評価コードで、E006〜E009 を1つずつ無効にする val の `B-control` ジョブを投入しました。採点対象は `match_complete` の `clip_002` の終了原因だけで、各設定について確定が戻るかを真偽値で記録します。

並行して train の無介入47クリップを追跡しました。固定対照の無介入では両モードとも誤確定0件でした。全有効版の局所判定でも `serve_restart_unresolved` と `service_contacts_uncorroborated` は確認されませんでした。切り替え結果を受けて、該当する判定を train の劣化条件とストレス条件で調べます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T030929Z_82b25dbac0eb_e014-val-attribution"]}}