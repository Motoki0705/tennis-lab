観測による挟み込みは不採用とし、実装を公開済みHEAD `4d30b328039fc3f31f74e4f1abf8829abb21c63a` に戻しました。新たな誤確定は開発seedで3件、未使用seedで1件でした。いずれも真の着弾は境界から0.075 m外で、接地時刻を0.91〜1.60フレーム早く推定したため、誤ってインと確定しました。

復帰後の対象134テストと #3815 のサーブ保留の再現に合格しました。記録PRへ差分と照合結果を反映する前に、V6と合成格子の再現を登録しました。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T180847Z_7bd23b0cad0c_issue-3802-bracket-record"]},"pr":3811,"head":"4d30b328039fc3f31f74e4f1abf8829abb21c63a","verification":[{"status":"failed","summary":"観測による挟み込みで新たな誤確定が3件と1件、総誤りが5件と3件。指定の採否条件に従い現行規則へ復帰"},{"status":"passed","summary":"復帰後の実装HEADで対象134テストと#3815のサーブ保留の再現に合格"}]}