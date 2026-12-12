`55d3b4f19` で回帰943件、PostgreSQL 統合32件、push 前の規約275件が通りました。

実データの両ビルドは専用 PostgreSQL の起動待ちで停止しました。後処理を確認し、入力監査結果を再利用して、一時DBの保存先を変えた直列ジョブを開始しました。

再開後に strict の全セル差分、20理由の保留数、上流由来の内訳を確認してから push・ready PR 作成へ進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T200155Z_bbdd068ff0b9_4511-resume-55d3b4f19"]},"pr":null,"head":"55d3b4f19afab21af928efcc25cd2c96466caaa9","verification":[{"status":"passed","summary":"対象HEADで回帰943件、PostgreSQL統合32件、prepush規約275件に合格。prepush所要265.92秒"},{"status":"failed","summary":"main 00f77c889と対象HEADの実データビルドは入力監査後、専用PostgreSQL起動待ちで停止。専用コンテナとボリュームの削除を確認"},{"status":"not_run","summary":"保存先を変更して両版を順に再開する独立ジョブを登録済み。全セル比較と保留内訳は結果待ち"}]}