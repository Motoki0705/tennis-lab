B00のS2に天候箱のcaster規則を適用し、fixtureから本番geometry・visibility bake・材質学習1万更新・直射判定までの33ジョブを共有キューに登録しました。疎点217,407個でS1との判定差は0件、箱内は81,557個でした。直射判定に使う8つの視点・光条件もS1と一致しました。

対象CPUテストは追加4件を含む12件、push前の規約テストは113件が通過しました。旧HEADのPython CIは成功し、新HEADのCI起動も確認しました。

本番前のsmoke・計測で消費した時間は0.126 GPU時間、GPUメモリの最大は2.39 GiBでした。残り2.67〜4.01 GPU時間は初期密度からの見積もりです。正式QAの32視点と1,024枚の生成は未投入で、直射判定の合格後にQAへ進みます。

`codex/parent-2710-issue-2710-r3dg` の完全HEADは `1bde5f43e31474221329076ddca6056b43b9e565`、R3DG forkの固定commitは `07f4f816c8f3c3261c7d50de200c75002270771b` です。[Draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) · [R3DG fork](https://github.com/Motoki0705/Relightable3DGaussian/commit/07f4f816c8f3c3261c7d50de200c75002270771b)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203611290683117389_2026-12-04T12-51-49-316882610Z_1222121_i2710-r3dg-b00-direct-sun.job"]}}