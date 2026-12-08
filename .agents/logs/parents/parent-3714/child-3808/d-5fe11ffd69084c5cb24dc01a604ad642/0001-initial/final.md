明治 V6 の3構成を取り込みから QA まで再生成しました。得点判定は S4 の着弾位置と水平誤差幅を使います。 [実装 PR #3833](https://github.com/Motoki0705/tennis-lab/pull/3833) · [計測記録 PR #3834](https://github.com/Motoki0705/tennis-lab/pull/3834)

| 構成 | クリップ内の勝者確定 | 試合系列の勝者確定 | 確定と参照の不一致 | QA 設問数 |
| --- | ---: | ---: | ---: | ---: |
| reviewed_sequence | 29 → 39 | 39 → 49 | 2 → 3 | 1,892 → 1,893 |
| annotated_sequence | 29 → 39 | 39 → 49 | 2 → 3 | 1,895 → 1,893 |
| auto | 30 → 30 | 36 → 35 | 6 → 6 | 1,043 → 1,027 |

表は train・val の合計です。クリップ内で確定した勝者と得点台帳の不一致は0件でした。Auto の val ではクリップ内の確定が6→4点になりました。#3802 の固定着弾参照は **161件確定・誤り0件**を再現しました。test は件数のみです。試合単位で保存される統計セルの split 別内訳は、理由つきの `null` としました。 [前後比較 JSON](https://github.com/Motoki0705/tennis-lab/blob/5521b96c8a2a838f25a2d9a83a57890be0fb61db/outputs/issue-3808/comparison-verified/before_after.json) · [比較表](https://github.com/Motoki0705/tennis-lab/blob/5521b96c8a2a838f25a2d9a83a57890be0fb61db/outputs/issue-3808/comparison-verified/report.md)

親に判断を戻すのは、注釈付き2構成で共通する train の `clip_026` の着弾です。当てはめは `out_long`、返球から導いた参照は `in`、同じ試行の GT v2 は `unknown` です。この着弾を使った QA が各構成で1問ずつ生成されました。教師データへ採用する前に、接地を複数視点で確認する案を記録しました。 [不一致の全件と対処案]([local path])

再生成は専用 DB `tennis-lab-3714-3808-final-v6` で976.48秒でした。回帰テスト1,007件と push 前の規約検査296件が通り、比較の再実行で6出力の SHA-256 が一致しました。 [計測記録]([local path]) · 保留 scenes [reviewed](https://github.com/Motoki0705/tennis-lab/blob/5521b96c8a2a838f25a2d9a83a57890be0fb61db/outputs/issue-3808/remeasured/reviewed_sequence/scenes.json) · [annotated](https://github.com/Motoki0705/tennis-lab/blob/5521b96c8a2a838f25a2d9a83a57890be0fb61db/outputs/issue-3808/remeasured/annotated_sequence/scenes.json) · [Auto](https://github.com/Motoki0705/tennis-lab/blob/5521b96c8a2a838f25a2d9a83a57890be0fb61db/outputs/issue-3808/remeasured/auto/scenes.json)

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3833,"head":"5521b96c8a2a838f25a2d9a83a57890be0fb61db","verification":[{"status":"passed","summary":"回帰テスト1,007件、push前の規約検査296件、Ruff・mypyに合格"},{"status":"passed","summary":"明治V6の3構成を976.48秒でQAまで再生成。比較の再実行で6出力のSHA-256が一致"},{"status":"passed","summary":"固定着弾参照で161件確定、誤り0件。新規不一致はclip_026の1着弾で原因と対処案を記録PR #3834に収録"}]}