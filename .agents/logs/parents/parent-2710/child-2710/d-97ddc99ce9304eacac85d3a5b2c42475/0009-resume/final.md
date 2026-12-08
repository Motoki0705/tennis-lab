A0の初回fitとvalは、queueサービスの `PATH` から `nvidia-smi` を見つけられず、学習・評価の起動前に終了しました。終了値は両方とも1で、checkpointは作成されていません。初回のログと計測記録を保存しました。[実行記録](https://github.com/Motoki0705/tennis-lab/blob/fa5a0805775286588d27cb7e4751b75d1d6cd35d/knowledge/runs/run-court-weather-sun-foundation/README.md)

WSLのドライバーディレクトリも探索するよう修正し、queue相当の `PATH` で実バイナリを解決できることをCPUで確認しました。CPUテスト14件が成功しました（10.60秒）。同じ凍結入力・学習設定でfitを1回再投入し、新しいfitの成功を確認してから走るvalも登録しました。

ローカルHEADは `fa5a0805775286588d27cb7e4751b75d1d6cd35d` です。A0の実測値は両jobの終了後に確認し、[PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188)へ反映します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203601471018744513_2026-12-04T15-35-28-981255486Z_732724_i2710-court-weather-sun-a0-val-r2.job"]}}