[PR #3757](https://github.com/Motoki0705/tennis-lab/pull/3757) をreadyで作成しました。HEADは `2c12559bc2797bc284f1192e01a12dd10fdbcaf1`、branchは `codex/parent-3700-issue-3721-primary` です。

レビューの自動修正後は、`worker-diagnostics --child N` が同じワーカーを再開するための `worker_result_id` を返します。古いIDで再開を拒否した場合も、理由と対象ワーカーの照会コマンドを返します。

初回受領から自動修正・マージを経て同じセッションに続行指示が届く回帰を含め、E2E 35件、単体32件、push前規約194件、pre-commitが合格しました。初回の回帰ジョブでは同名ファイルの収集エラーがあり、該当する単体テストは別起動で検証しました。実環境の写しでは #3739 の修正ターン3件と候補検査を確認済みです。本番セッションでの再開は未確認です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3757,"head":"2c12559bc2797bc284f1192e01a12dd10fdbcaf1","verification":[{"status":"passed","summary":"E2E 35件に合格。結果受領、レビュー依頼、自動修正、マージ、同一セッション再開を確認"},{"status":"passed","summary":"同名ファイルの収集エラーを切り分け、単体テストを別起動して32件に合格"},{"status":"passed","summary":"対象HEADでpush前規約テスト194件とpre-commitに合格"},{"status":"passed","summary":"実環境の写しでPR #3739の修正ターン3件を照合し、進行記録315件とCLI入口49件のruntime.verifyに合格"},{"status":"not_run","summary":"本番セッションでの再開。実レビュアーと実ワーカーの起動は0回"}]}