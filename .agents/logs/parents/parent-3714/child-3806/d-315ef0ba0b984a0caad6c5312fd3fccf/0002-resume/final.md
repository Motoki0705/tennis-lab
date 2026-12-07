#3806 の実装候補を `c746cb2b75d2d2cd9386ea26aef4a92b91cea964` に固定しました。3D軌道の区間分割、未確認区間の記録、物理接触と C3 の役割の分離を実装しました。 [#3806 の進捗](https://github.com/Motoki0705/tennis-lab/issues/3806#issuecomment-7492124537) · [取り込んだ #3811](https://github.com/Motoki0705/tennis-lab/pull/3811)

関連単体テスト331件と、専用 PostgreSQL `tennis-lab-3714-3806-tests` での取り込み検証2件が通りました。pre-commit の mypy は、型の参照先も含めた実行で合格しました。

train 47点の計測と PostgreSQL 回帰を独立ジョブに登録しました。結果を受け取ったら、種類別の精度、既決点の保持、`certain` の一致率を確認し、条件を固定して val を評価します。V6 の受入条件は検証待ちです。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T183224Z_21053d6f8019_i3806-trajectory-train","20261207T183225Z_2bb5e12ecca0_i3806-trajectory-postgres"]},"pr":null,"head":"c746cb2b75d2d2cd9386ea26aef4a92b91cea964","verification":[{"status":"passed","summary":"関連単体テスト331件と専用PostgreSQLの取り込み検証2件に合格。参照先を含むpre-commitでRuffとmypyに合格"},{"status":"not_run","summary":"V6 train 47点とPostgreSQL回帰を起動済み。certainの条件固定後にvalを検証"}]}