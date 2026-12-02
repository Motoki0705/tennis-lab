#3208 の修正と回帰テストを作業ブランチに実装しました。`status` でrunの契約、終了、回収を確認できれば、その結果だけで停止済みと扱います。未確認の場合は `stop` を試み、停止を確認できなければ削除を止めます。

修正前は回収済みrunに `stop` が1回送られ、期限削除が終了コード1を返すことを再現しました。修正後は重点E2E 9件が4.09秒で成功し、pre-commitのRuffとmypyも通過しました。

指定のE2E 6ファイルをローカルジョブで実行中です。成功を確認した後、コミット、push前の規約テスト、ready PR作成へ進みます。実機3件の削除はmerge後に親が確認します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T194925Z_ca85865d6b15_worktree-expiry-e2e"]}}