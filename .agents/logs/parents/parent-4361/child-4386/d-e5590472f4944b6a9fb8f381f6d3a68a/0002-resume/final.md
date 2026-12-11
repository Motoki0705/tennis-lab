Papers の既定の「読了」が0件なら、未確認の件数と「未確認の論文を表示」ボタンが出るようにしました。実データではボタン1回で120件を表示できました。利用者が条件を選んで0件になった場合は、従来のメッセージが出ることも確認しました。修正と検証結果を [PR #4425](https://github.com/Motoki0705/tennis-lab/pull/4425) に反映済みです。

追加した回帰テストを含む読書ライブラリの5件、lint、単体テスト245件、build、push 前の規約テスト176件が合格しました。全38件のブラウザ検証は実行中です。完了通知後に結果をPRへ追記します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T190657Z_3be3fd4128d0_papers-4386-default-empty-e2e"]},"pr":4425,"head":"de1b378bd86ddbdfd4af359829176aed30d3bd6f","verification":[{"status":"passed","summary":"全件未確認の固定例で件数と1クリック遷移を確認し、手動絞り込みの0件表示も検証。読書ライブラリのブラウザテスト5件に合格"},{"status":"passed","summary":"npm startで実データの未確認120件をボタン1回で表示"},{"status":"passed","summary":"lint、単体245件、build、pre-commit、push前の規約テスト176件が正常終了"}]}