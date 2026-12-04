修正版の train・val を同じ6設定で再評価し、選手係数 `0.5`、境界修復コスト `2.0` をコミット `78d885b9c7b4e7dddd285b1484d1919fca21004d` で固定しました。開発出力は train 47点・val 11点で、test 由来の行・集計がないことを確認しました。

val の勝者エンドの新規正解確定は1件で、事前基準の2件に届きませんでした。初回の固定出力7本は共有 Drive への保存と検証が完了しました。固定コミットで2回目の test 採点を6条件まとめて投入しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T061249Z_9b8a59d80593_c18-major-frozen-evaluation"]}}