[#2888](https://github.com/Motoki0705/tennis-lab/pull/2888) を ready で作成し、`Closes #2789` とCIの起動を確認しました。base は `main` の `d648f56c911a523e465aa224d767ef00ebb12e95`、HEAD は `773c017370244b09ad873dc75156718b7534be62` です。

PRのHEADで342モジュールの境界違反は0件、選手動作補正とanalyticsの194件、追加CLI、Hydra 11設定、Ruff・mypyが通過しました。#2827との仮マージも境界違反0件です。載せ替え前の横断検証の実測と、PRのHEADで確認した結果は本文に記録しました。

同じPRのHEADで横断 pytest・PostgreSQL・CLI/UI・保存済み成果物を再検証中です。完了後に実測をPR本文へ反映します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T074407Z_6fcec0765cb1_tennis-scene-pytest-pr-2789","20261129T074407Z_064eb95d2328_tennis-scene-postgres-pr-2789","20261129T074407Z_e0538146321a_tennis-scene-smoke-pr-2789","20261129T074407Z_77e7b5bf1db5_tennis-scene-archives-pr-2789"]}}