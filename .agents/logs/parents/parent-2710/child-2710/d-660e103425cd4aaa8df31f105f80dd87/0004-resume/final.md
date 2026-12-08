[draft PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) を更新しました。tennis-labのHEADは `44db2d697b71be050384ed4df2df233bfb016b7d`、[GS-IR forkの固定commit](https://github.com/Motoki0705/GS-IR/tree/e5b6ed7373d7e3b9ba048cd19c22beefff6f8c6d) は `e5b6ed7373d7e3b9ba048cd19c22beefff6f8c6d` です。

CPUテスト22件とpre-push規約テスト113件が通過しました。独立環境でTorch 2.9.1+cu130とCUDA 13.0を確認し、5つのCUDA拡張をビルドしてnative `sm_120` を検証するCPUジョブを登録しました。GPU消費は0時間で、smokeと本番費用の実測見積もりはビルド結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T013037Z_4027b1992799_i2710-gsir-wheels"]}}