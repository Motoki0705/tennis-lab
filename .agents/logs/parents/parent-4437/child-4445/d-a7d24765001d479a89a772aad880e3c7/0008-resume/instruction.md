PR #4537 は正式レビューの指摘B1〜B9を `6b64ffcfbe84b061c0537bcea18cd956947ec177` で修正したうえでマージされた（merge commit `0dff0cc42f6763d4cd9c31a016cfef4e9c7d8079`）。

修正ターンで、検証jobの完了前に push して wait を報告したため、CLIの照合が `blocker_repair_failed`（PR HEAD changed while blocker verification was waiting）で止まった。親が差分・データ層テスト155件・prepush 281件・3 dataset の全ファイル検証・全体CI 49013368759 と main CI 48995989658 の比較（失敗集合216件一致）を確かめ、`confirm_fix` で進めた。今後の修正ターンでは、wait を返すターンでは push せず、job の結果を受けた再開ターンで push してその HEAD を報告すること。

マージ後の確認として、統合先コミット `0dff0cc42` で次を行い、結果をPRに記録して報告すること。
1. E: の3 dataset（Web・TrackNet・Meiji）を `0dff0cc42` の reader で全ファイル検証し、digest が `ae40f487…`・`ee2d0302…`・`d05b2336…` のまま一致する。
2. データ層のテストが合格する。
3. 全体CIを `0dff0cc42` で実行し、同じ時期に手動実行したmainの全体CIと比べて新しい失敗が0件である。他の変更による差分は原因とともに区別して示す。

新しい失敗が見つかって #4537 が原因なら、修正PRを出してよい。原因が他の変更なら報告にとどめる。
