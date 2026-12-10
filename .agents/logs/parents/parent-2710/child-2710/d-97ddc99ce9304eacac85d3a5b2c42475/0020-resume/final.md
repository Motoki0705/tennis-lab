4 workerと0 workerで、固定重み、10 batchの入力ハッシュ、全50指標が完全に一致しました。4 worker側は29.32秒で完走し、ホストのサンプルピークは8.991 GiB、GPUは2.983 GiBでした。

fit-r5は再起動に伴う終了値143で中断しました。再開用checkpointがなかったため、設定と空の計測ファイルを退避し、fit-r6を更新0から投入しました。解決済み設定の差分は出力先のパス1箇所でした。fit-r6は実行中で、依存する実val-r6も登録済みです。

対象CPUテスト31件が合格し、knowledge検証は841ノードでエラー・警告0件でした。PR本文は更新済みです。計測記録を含むHEAD `30ffaecdcccb1c32563bd1540f6d16b0fa585625` はpush前検証中です。 [PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T235839Z_e2e4d759d6cf_court-weather-sun-prepush-restart-a0"]}}