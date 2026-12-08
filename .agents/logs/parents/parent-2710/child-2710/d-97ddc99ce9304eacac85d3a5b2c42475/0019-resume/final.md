HEAD `9b78be55eb12e1c34561013779287225aceef69a` をpushし、PR本文に4 workerの再試行条件と検証結果を追記しました。規約テスト212件（233.17秒）と対象CPUテスト31件（9.01秒）が合格し、CIとKnowledge libraryの起動を確認しました。 [PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188)

4 worker側はホスト上限10 GiBで計測中です。前回の0 worker側と重み、10 batchの入力ハッシュ、全指標が完全に一致すれば、validation 0 workerで本番fitに進みます。本番fitと実valは登録済みで、最終段の実valの終端を待ちます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203591753855605627_2026-12-04T18-17-26-144394372Z_4060079_i2710-court-weather-sun-a0-val-r5.job"]}}