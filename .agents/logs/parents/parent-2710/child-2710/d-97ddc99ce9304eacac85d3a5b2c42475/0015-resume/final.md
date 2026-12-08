規約テスト212件の成功（236.36秒）を確認し、HEAD `0d510ac6c9d23bf8a134f9ebe90694088a66ed4f` をpushしました。checkpointの直接保存、固定重みでの比較設計、停止時の測定値をPR本文に追記し、CIの起動を確認しました。 [PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188)

4 worker側はcheckpointの直接保存を完了しました。validation開始後、最初のbatchの記録前にホストメモリが8.78 GiBに達し、8 GiB上限で停止しました。内訳は匿名4.87 GiB、マップ済み3.91 GiBで、GPU全体のピークは1.57 GiBでした。

0 worker側は実行中で、本番fitと実valはqueue待機中です。4 worker側の指標が欠測のため、本番fitは比較条件を満たせず入口で停止する見込みです。最後の実valの終端を待ちます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203593986885747493_2026-12-04T17-40-13-114252506Z_3240406_i2710-court-weather-sun-a0-val-r4.job"]}}