共通部分の試作は、合成格子で開発seedに78件、未使用seedに50件の誤確定が出たため不採用としました。指定どおり前後の傾きの大きい方を使う規則に戻しました。この規則でも、拡張した格子では各seedに2件の誤確定があります。

main 取り込み直後のV6では、train 129/137件、開発データのval 32/36件が確定し、誤りは0件でした。合計161件で受入条件の162件に1件届かず、clip_010とclip_044は保留のままです。

統合時の型と、現行CLIの文言に合わなくなっていたテスト2箇所の期待値を修正しました。対象134テストと #3815 のサーブ保留の再現に合格し、コミット `4d30b328039fc3f31f74e4f1abf8829abb21c63a` で最終検証を実行中です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T174334Z_904cdef104b7_issue-3802-b2-finish-v6","20261207T174334Z_598344b21fbb_issue-3802-b2-finish-regression","20261207T174334Z_2b1268be6c4d_issue-3802-b2-finish-prepush","20261207T174514Z_6f65c9a634e4_issue-3802-b2-candidate-repro"]},"pr":3811,"head":"9a23b52d9da3f6ce93c71ff3ae4b8f95fa7bcc98","verification":[{"status":"passed","summary":"統合修正後の対象134テスト、#3815のサーブ保留再現、コミット時のRuff・mypyに合格"},{"status":"failed","summary":"共通部分の試作は誤確定78件・50件のため不採用。従前の規則では拡張合成で各seedに2件、V6再計測では161/173件確定・誤り0件で件数が1件不足"}]}