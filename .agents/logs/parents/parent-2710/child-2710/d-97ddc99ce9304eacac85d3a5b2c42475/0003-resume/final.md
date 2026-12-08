[ready PR #3188](https://github.com/Motoki0705/tennis-lab/pull/3188) を作成し、PRでCIが起動したことを確認しました。ブランチは `codex/parent-2710-issue-2710-primary`、HEADは `b78fc49a4e5d56ab64cd320b1fbd7d4c248c037a` です。pre-commit、push前検査212件、対象テスト18件が通過しました。

PRには、B00の2,048視点の凍結、A0の公開、編集対象1,024 IDでのJPEG差し替え検証、実画像registryの照合を記録しました。A0の100更新計測は共有queueで実行待ちです。計測結果を受領後、更新時間・ピークVRAM・checkpoint時間と、5条件を6 GPU時間に収める共通Uの候補を報告します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203855202049523491_2026-12-01T17-06-37-950476508Z_1203142_i2710-court-weather-sun-a0-speed.job"]}}