旧checkoutからSessionEndが呼ばれると、表示は消えても掲示板の受信経路が残ることを再現しました。既存の `herdr-claude-hook` に終了処理をまとめ、同じテストで受信経路も解除されることを確認しました。

自己検査の対象18件が成功しました。旧agyラッパーは変更前のmainから取り出して実行し、複数担当の表示を消去しても別paneの表示が保たれることを確認しました。分割registryの途中保存では配送が停止し、期限処理の再実行では2件とも解除され、重複なく報告されました。

`tests/e2e/agents_ops` 全体と関連テスト、および残りのCI相当範囲の検証を起動しました。結果を確認してからコミットし、規約テストを通して同じPRへpushします。 [PR #3219](https://github.com/Motoki0705/tennis-lab/pull/3219)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T020608Z_1bceda2ec3fb_pr3219-selfcheck-ops","20261202T020754Z_d6c20beabf2f_pr3219-selfcheck-ci"]}}