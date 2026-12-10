PyAV 18.1.0 で val 64件の実デコードと Web 動画51ファイルの SHA-256 照合が通過しました。所要は53.86秒です。 [事前検証とジョブの記録](https://github.com/Motoki0705/tennis-lab/pull/4081#issuecomment-7563589388)

両モデルの1回目の再試行を、同時24件・バッチ上限32,768で排他 queue に登録しました。結果受領後に4経路の一致数と不一致サンプルの重なりを集計します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203154505406591403_2026-12-09T19-44-54-593408596Z_3301981_i4067-m2-base-offline24-media.job","0-8203154504980863767_2026-12-09T19-44-55-019136232Z_3302029_i4067-m2-a1-e03-offline24-media.job"]},"pr":4081,"head":"b769713d65911d96d8ff3a9324df82387a9e28b3","verification":[{"status":"passed","summary":"PyAV 18.1.0で64件の入力・質問ハッシュ、実デコード、Web動画51ファイルの照合を確認"},{"status":"not_run","summary":"GPU時間60分の上限内で同時24・バッチ上限32768の各モデル1回目の再試行を登録。結果待ち"}]}