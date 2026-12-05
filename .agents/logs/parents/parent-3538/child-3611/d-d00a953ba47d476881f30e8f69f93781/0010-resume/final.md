レビュー round 2 の4件を `90c6472080d5b69bd3819dbc2fd662cf6b67263a` にコミットしました。[PR #3631](https://github.com/Motoki0705/tennis-lab/pull/3631)

位置APIは空ページにも集計世代を返します。`0013_positioning` は位置行かゾーン指標が残る場合に降格を拒否します。固定V6の検証に全ページと36セルの照合を追加し、DB構築は専用コンテナと接続先を最初の書き込み前に確認します。

短時間の単体・契約52件、pre-commit、TypeScript契約型検査は成功しました。専用DBでの空DB構築・V6照合、関連回帰、prepushを投入しました。3件の結果を確認してから同じPRにpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T181934Z_f49e574b75f0_positioning-review2-v6","20261205T181935Z_2c3d8ac26c24_positioning-review2-regression","20261205T181935Z_4c466b3698ce_positioning-review2-prepush"]}}