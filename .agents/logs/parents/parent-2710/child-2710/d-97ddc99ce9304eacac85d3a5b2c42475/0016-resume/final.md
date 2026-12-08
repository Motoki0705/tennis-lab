A0の4件はすべて終了しました。4 worker・0 workerの両方でcheckpointの直接保存が完了し、保存ファイルとモデル重みのSHA-256が一致しました。 [計測記録](https://github.com/Motoki0705/tennis-lab/blob/7fb17505f9f7ca91bf2cfc047172c6bddc347eb2/knowledge/nodes/court_detection/000087-run-court-weather-sun-a0-validation-memory-20261205.md)

- **4 worker** は最初のbatchの記録前にホストメモリが8.776 GiBに達し、8 GiB上限で停止。
- **0 worker** は10 batchを43.81秒で完走。ホストピークは6.161 GiB、GPUピークは2.983 GiB。

入力と指標の一致を確認できず、本番fitと実valは入口で停止しました。A0の実val指標、初期重み・draw順の実測ハッシュ、旧・新checkpointの重み比較は欠測です。4件のqueue占有は788.74秒でした。

[PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188) の本文は更新済みです。計測記録のcommit `7fb17505f9f7ca91bf2cfc047172c6bddc347eb2` はpush前検証中です。GPUの再投入には、最終validation前に学習用workerを解放し、同じ固定重みで4 workerと0 workerの比較をやり直すか、親の判断が必要です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T180314Z_970a5d95ccb1_court-weather-sun-prepush-direct-validation-results"]}}