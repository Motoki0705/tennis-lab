対象指定なしの `receive-worker` が、担当内の全進行から未受領の出来事を1件ずつ返すよう修正しました。CLIの案内には、担当全体を待つ操作と `--run-id` で1本に絞る操作を示しました。[レビュー可能な PR #3850](https://github.com/Motoki0705/tennis-lab/pull/3850)

親 #3700 の実stateの写しでは、修正前に時間切れだった操作で、修正後は PR #3791、#3767 の完了を順に1回ずつ受領できました。回帰テストでは3本の並行完了、最新以外の親待ち・異議、受領済みと前の担当の完了の除外を確認しました。

関連テスト23件、push前の規約テスト201件、pre-commit が通過しました。実稼働での確認は、マージ後に更新世代で受領待ちを起動した時点から行えます。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3850,"head":"7747204a79a6a0c5c6bbcf106bfd83508482f20d","verification":[{"status":"passed","summary":"受領・案内・引継ぎの関連テスト23件に合格。並行完了の回帰は修正前に失敗することを確認"},{"status":"passed","summary":"親 #3700 の実stateの写しで PR #3791 と #3767 の完了を各1回受領し、マージコミットを照合"},{"status":"passed","summary":"push前の規約テスト201件とpre-commitのRuff・mypyに合格"}]}