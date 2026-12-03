E001 の全11 validation clip の診断を CPU ローカルジョブに投入しました。実行 HEAD は `0bc1cec7d843ad0b8a50dd12adebf127dd4b0989` です。#3307 の保存済み基準・参照を使い、棄却された胴体のカメラ別残差を計算します。 [再現コマンド](https://github.com/Motoki0705/tennis-lab/blob/0bc1cec7d843ad0b8a50dd12adebf127dd4b0989/outputs/e001/repro.sh)

clip_002 の試走では欠落16 frame、135°以上の差7 frameが固定採点と一致しました。既存テスト17件、合成検査11項目が通過しました。ジョブの結果を受け取った後、全件の内訳と Markdown 報告を照合します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T024726Z_ab6284e2075d_i3308-e001-v6-val"]}}