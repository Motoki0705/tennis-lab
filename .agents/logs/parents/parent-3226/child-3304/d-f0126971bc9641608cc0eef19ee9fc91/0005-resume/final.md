DATA rootを修正した固定7本の比較を、共有GPU queueに排他枠で1回再投入しました。

投入前に、両版で標準・候補生成・T2・`prepare`・`run` の入力パスと設定をCPUで検証しました。改善前44.72秒、改善後44.86秒で、CUDA初期化は0件です。ジョブ冒頭でも同じ検証を実行し、両版が通過してからGPU段を開始します。 [再投入と検証の記録](https://github.com/Motoki0705/tennis-lab/issues/3304#issuecomment-7391170297)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203670573853308146_2026-12-03T20-23-46-146691853Z_1308369_i3304-fixed-seven-e2e.job"]}}