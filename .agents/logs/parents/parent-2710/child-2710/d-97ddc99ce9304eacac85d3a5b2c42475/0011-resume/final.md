A0の短い比較計測2件、本番fit、依存付き実valを共有queueに登録しました。本番fitは、validationの4 workerと0 workerで入力ハッシュと指標が一致し、ホストメモリが下がった場合に進みます。GPUでの確認は結果待ちです。

修正はfit中のvalidationのworker数に限定しました。初期重みは学習開始時に、9,600 drawの順序とcheckpointのハッシュは最終保存直後に記録します。旧checkpointは新しいA0との比較に使います。CPUテストは21件成功しました（9.44秒）。[実行手順](https://github.com/Motoki0705/tennis-lab/blob/0f15b9810f27b89696bbb1830cbfdbbe55ebe2e8/knowledge/runs/run-court-weather-sun-foundation/README.md)

ローカルHEADは `0f15b9810f27b89696bbb1830cbfdbbe55ebe2e8` です。push前の規約テストを起動しました。成功確認後に [PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188) を更新します。後続の実valは `0-8203596902780095600_2026-12-04T16-51-37-219904399Z_2171282_i2710-court-weather-sun-a0-val-r3.job` です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T165351Z_c92b49f591b3_court-weather-sun-prepush-val-memory"]}}