[Ready PR #3767](https://github.com/Motoki0705/tennis-lab/pull/3767) を作成しました。ブランチは `codex/parent-3700-issue-3755-primary`、検証済みHEADは `45f0507503de5cbc9237560c5875e74b928a6875` です。

実データ27,845ファイルの写しと代替GitHubで、旧版は300秒で打ち切られ、判断ログの公開は0件でした。修正版の全親対象回収は242.3秒と208.1秒で終了し、2回目で #3700 の判断ログ421件を保存しました。判断ログの残件は0件になり、既存ワーカーログ6件は照会に残りました。

回帰558件、push前の規約テスト194件、pre-commitに合格しました。中断を注入したテストでは、親の `status` に `service_timeout`、停止段階、公開残件が表示されました。

マージと世代有効化後、親はメインcheckoutで `spin ops install parent-publications`、`spin ops on parent-publications`、`spin ops run parent-publications` を実行できます。`spin ops logs parent-publications --lines 100` で5分以内の終了を確認し、`tl parent --repo Motoki0705/tennis-lab --parent 3700 status` の判断ログ残件と、mainの `.agents/logs/parents/parent-3700/` を照合してください。`maintenance_budget_exhausted` が出た回は、次の定期回収で再開位置が進むことを確認してください。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3767,"head":"45f0507503de5cbc9237560c5875e74b928a6875","verification":[{"status":"passed","summary":"対象HEADで回帰558件（186.77秒）、push前の規約テスト194件（90.38秒）、pre-commitに合格"},{"status":"passed","summary":"実stateと27,845ファイルの写しで旧版は300.001秒で打ち切られ、公開0件。修正版の全親回収は242.268秒と208.071秒で、2回目に#3700の判断ログ421件を保存し残件0件を確認"},{"status":"passed","summary":"規模テストで入力48→96件に対しパス処理は旧版19,157→75,173回、修正版145→289回。実ログの比較可能な2規模で生成READMEのSHA-256が一致"},{"status":"passed","summary":"失敗注入でservice_timeout、処理段階、残件、git_failedを親の照会から確認"},{"status":"not_run","summary":"実環境でのunit有効化とGitHubへの公開確認はマージ・世代有効化後の親の受入項目"}]}