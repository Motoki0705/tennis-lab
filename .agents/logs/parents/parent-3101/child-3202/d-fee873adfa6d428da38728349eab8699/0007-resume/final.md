初回の全体検証は7,473件成功、7件失敗でした。前HEADのCIでも失敗した4件は、期限処理のfixtureに期限IDを渡し、掲示板の改名テストで複数担当の表示を事前に同期することで解消しました。 [前HEADのCI](https://github.com/Motoki0705/tennis-lab/actions/runs/46789340041)

残る3件は、セッションIDの継承とPythonのテストパッケージ解決を隔離して解消しました。失敗した7件は再実行ですべて成功（109.06秒）し、pre-commitも通過しました。

資源待ちで取り消された残りのCI相当検証は、CPU枠を4から2に減らして再投入しました。結果を確認してからコミットし、push前の規約テストへ進みます。 [PR #3219](https://github.com/Motoki0705/tennis-lab/pull/3219)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T031626Z_94907ccda197_pr3219-selfcheck-ci-retry"]}}