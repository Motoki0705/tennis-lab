[PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188) を `0f15b9810f27b89696bbb1830cbfdbbe55ebe2e8` に更新しました。規約テスト212件とrunローカルCPUテスト21件が成功し、PR本文にA0の中断経緯、validationのメモリ対策、実測ハッシュの記録方法を追記しました。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47382094801) と [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/47382094719) が起動済みです。

短いGPU比較2件、A0本番fit、依存付き実valは共有queueで待機中です。比較の入力ハッシュと指標が一致し、ホストメモリが下がった場合に本番fitが進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203596902780095600_2026-12-04T16-51-37-219904399Z_2171282_i2710-court-weather-sun-a0-val-r3.job"]}}