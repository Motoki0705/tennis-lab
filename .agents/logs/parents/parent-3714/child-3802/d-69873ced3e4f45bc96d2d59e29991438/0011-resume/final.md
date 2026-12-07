[実装PR #3811](https://github.com/Motoki0705/tennis-lab/pull/3811) に `4d30b328039fc3f31f74e4f1abf8829abb21c63a` をpushしました。回帰881件、push前規約検査296件に合格し、#3815のサーブ保留も維持できています。

最終HEADでのV6は161/173件確定・誤り0件で、受入条件に1件届きません。拡張した合成格子では、維持した規則にも各seedで2件の誤確定が残りました。記録PRの更新に向けて、計測結果と再現手順を収録したコミット `ee5a616165fe9392fb23cdbce7b008d2f864ce4f` の再現検証を登録しました。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T175234Z_2941006e0e11_issue-3802-b2-record-final"]},"pr":3811,"head":"4d30b328039fc3f31f74e4f1abf8829abb21c63a","verification":[{"status":"passed","summary":"最終HEADで回帰881件、規約296件、#3815のサーブ保留の再現に合格"},{"status":"failed","summary":"V6は161/173件確定・誤り0件。受入数162件に1件不足し、拡張合成では維持した規則にも誤確定が各seedで2件残る"}]}