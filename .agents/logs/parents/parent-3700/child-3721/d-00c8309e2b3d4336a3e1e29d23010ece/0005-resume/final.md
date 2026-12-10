修正は `2c12559bc2797bc284f1192e01a12dd10fdbcaf1` にコミットしました。自動修正後は `worker-diagnostics --child N` が再開用の `worker_result_id` を返します。古いIDで拒否された場合も、応答は対象ワーカーの照会を案内します。

管理ワーカーの回帰を含む短時間テスト33件とpre-commitに合格しました。実環境の写しでは #3739 の修正ターン3件のIDを照合し、別の子では使えないことを確認しました。候補検査も進行記録315件とCLI入口49件で合格しました。

マージ後の同一セッション再開を通すE2Eとpush前規約テストを投入済みです。両方の成功を確認してからpushし、新しいready PRを作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T123412Z_3babbd9848d4_issue3721-repair-resume-e2e","20261207T123412Z_1d8798bed143_issue3721-repair-resume-prepush"]},"pr":null,"head":"2c12559bc2797bc284f1192e01a12dd10fdbcaf1","verification":[{"status":"passed","summary":"管理ワーカーの修正後の再開ID照合を含む短時間テスト33件が合格"},{"status":"passed","summary":"対象HEADのpre-commitでruffとmypyが合格"},{"status":"passed","summary":"実環境の写しでPR #3739の修正ターン3件の再開IDを照合し、別の子での利用を拒否"},{"status":"passed","summary":"実環境の写しで進行記録315件とCLI入口49件のruntime.verifyが合格"}]}