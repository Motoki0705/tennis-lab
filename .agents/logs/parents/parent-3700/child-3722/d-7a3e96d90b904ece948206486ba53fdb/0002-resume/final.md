廃止したCLI入力を参照していた共有memoryを現行の仕様に合わせて更新しました。参照検査、pre-commit、実運用stateの写しに対する `runtime.verify` は合格しました。

回帰テストはセッションIDを起動元で外す形に修正し、規約テストとともに再投入しました。両方の成功を確認してからpushし、ready PRを作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T102952Z_b9a0e7bd8dc1_parent-records-regressions","20261207T102952Z_12ce866d4b67_prepush"]},"pr":null,"head":"f658baac3033aac60481782e525e5e80013f506b","verification":[{"status":"passed","summary":"共有memoryの生成・引用契約とレビュー引数の回帰テスト2件に合格"},{"status":"passed","summary":"対象HEADのpre-commitでruffとmypyに合格"},{"status":"passed","summary":"実運用stateの写しでruntime.verifyに12.18秒で合格。保存済みの親registry・レビュー進行など5項目と49入口を確認"}]}