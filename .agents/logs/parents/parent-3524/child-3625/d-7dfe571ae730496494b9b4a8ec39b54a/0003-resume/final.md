[PR #3650](https://github.com/Motoki0705/tennis-lab/pull/3650) のレビュー指摘3件を、同じブランチの `f095faf44245c32b9cec35f3f7e68061c5dafe6a` にコミットしました。保存済み球観測v5の再捕捉情報を復元するテストを追加し、廃止CLI専用の補助とテストを削除しました。再現リンクは、記録・見出し・CLIが揃う削除前のコミットに固定しました。

関連pytest 81件とRuff・mypyが通過しました。固定V6 `clip_000` の356フレームで球観測を照合し、公開選手IDの2方式も読み込めました。analyticsとprepushの成功を確認してから、同じPRへpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T154136Z_ec42cfb205d3_issue-3625-major-analytics","20261205T154136Z_631484ee4330_issue-3625-major-prepush"]}}