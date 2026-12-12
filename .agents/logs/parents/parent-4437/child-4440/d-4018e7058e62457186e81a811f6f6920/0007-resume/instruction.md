## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T131401Z_36c74f8e2373_issue-4440-final-ci-48978466146",
      "name": "issue-4440-final-ci-48978466146",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1246.434,
      "log": "[local path]",
      "log_excerpt": "PU tests (9)\"},{\"conclusion\":\"failure\",\"databaseId\":150645816954,\"name\":\"CPU tests (8)\"},{\"conclusion\":\"failure\",\"databaseId\":150645817012,\"name\":\"CPU tests (6)\"},{\"conclusion\":\"failure\",\"databaseId\":150645817051,\"name\":\"CPU tests (7)\"},{\"conclusion\":\"failure\",\"databaseId\":150651542719,\"name\":\"Python\"}],\"status\":\"completed\",\"url\":\"https://github.com/Motoki0705/tennis-lab/actions/runs/48978466146\"}"
    }
  ]
}
