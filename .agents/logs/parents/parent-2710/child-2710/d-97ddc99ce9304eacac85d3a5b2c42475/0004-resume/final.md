初回の速度計測は、実画像registryのパスが設定検証で拒否され、学習開始前に停止しました。registryをartifact rootからの相対パスに直し、実際の公開入力で設定が解決することをCPUで確認しました。

修正コミットは `5fa265e3d80ea31b4f5a3056d2728feb66850d2c` です。同じ100更新・batch 8の条件で再登録しました。新しいqueueジョブは `0-8203853087972468752_2026-12-01T17-41-52-027531247Z_1585784_i2710-court-weather-sun-a0-speed-r2.job` です。push前検査の通過後、[PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188) に反映します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T174151Z_959bd431c9a7_court-weather-sun-prepush-probe"]}}