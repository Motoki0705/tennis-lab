main `30c0203fd` を取り込み、競合を解消した `671c13cf3` をローカルにコミットしました。

- 相手の返球を優先する規則 `prefer_opponent_reply` と、着地位置の集計から除外する規則 `exclude_disputed_landing` を追加しました。
- プレー外のバウンド除外、採用済みバウンドによるサーブ判定、strict・選手位置の指紋維持を統合しました。
- 関連44件と pre-commit が通りました。

実データ再集計、回帰テスト、push 前の規約テストを独立ジョブで開始しました。再開後に残存理由を調査し、検証成功後に既存 PR #4629 を更新します。現時点では未pushです。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T203956Z_52309df40ef7_4511-combined-671c13cf3","20261212T203957Z_970262efa737_4511-tests-671c13cf3","20261212T203957Z_4b76ec3ce6b9_4511-prepush-671c13cf3"]},"pr":4629,"head":"671c13cf321c453cf4fcd20c86599a87a87e99e5","verification":[{"status":"passed","summary":"main 30c0203fdとの競合を解消。関連単体44件と変更全体のpre-commitに合格"},{"status":"passed","summary":"保存入力の幾何行28で相手の返球を優先してinとし、元の幾何判定と優先規則の推定記録を確認"},{"status":"not_run","summary":"統合HEADの実データ比較・指紋検証、回帰テスト、prepushは独立ジョブで結果待ち。PRへのpushは未実施"}]}