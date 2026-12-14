[PR #4630](https://github.com/Motoki0705/tennis-lab/pull/4630) をreadyで作成しました。対象HEADは `c60a417fbce9f47a25467c7021d5fb122b34c767` です。

- 関連テストは1,167件合格、5件skip
- push前の規約テストは373件合格
- knowledge検査は分岐点との比較でエラー・警告0件
- PRとmainの全体CIを手動起動済み

実データ同値検査を共有queueに登録しました。結果確認後、短い学習とCI差分の確認を進めます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8202892465213501456_2026-12-12T20-32-14-786498543Z_3205142_i4569-equivalence-c60a417fb.job"]},"pr":4630,"head":"c60a417fbce9f47a25467c7021d5fb122b34c767","verification":[{"status":"passed","summary":"関連テスト1167件合格・5件skip（189.61秒）、規約テスト373件合格（279.52秒）"},{"status":"passed","summary":"生成キャッシュを分離し分岐点とのknowledge検査970ノードでエラー・警告0件。比較基準のコード・設定268ファイルもGit blobと一致"},{"status":"not_run","summary":"実データ同値検査はqueue登録済み。短い学習とPR・mainの全体CI失敗集合比較は再開後に実施"}]}