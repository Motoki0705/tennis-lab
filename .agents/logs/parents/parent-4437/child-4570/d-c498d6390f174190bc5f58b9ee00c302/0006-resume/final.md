[PR #4651](https://github.com/Motoki0705/tennis-lab/pull/4651) を `0537776b144f2773183e01834806043a420ab026` に更新しました。

- 教師マスク関連26件、規約373件、出力配置110件、変異検査、実データ照合が合格しました。
- 回帰テストは1,283件合格、2件skip、旧 pose HTTP テスト1件が失敗しました。
- 新しい Web 入力での HTTP 境界検査は合格しました。既存の pose テストのみを修正する権限は親の判断待ちです。

[PR の CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49034807189) と [main の CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49034810758) の比較を独立 job に渡しました。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T223403Z_b7baa0bd3c22_i4570-ci-4651-0537776b1"]},"pr":4651,"head":"0537776b144f2773183e01834806043a420ab026","verification":[{"status":"passed","summary":"最新HEADでruff・mypy、規約14群373件（390.57秒）、出力配置110件、Node17件、変異検査と3出自の実データ照合が合格"},{"status":"passed","summary":"教師マスク関連26件と、新Web datasetを使いpose側のみを代替したHTTP境界検査が合格"},{"status":"failed","summary":"回帰1,283件合格・2件skip・旧pose HTTPテスト1件失敗。players配下のテストのみの変更可否は親判断待ち"},{"status":"not_run","summary":"最新PRとmainの同時期手動CI比較は独立jobの結果待ち"}]}