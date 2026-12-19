## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261219T164231Z_4e58823018ff_tl4781-ci-results",
      "name": "tl4781-ci-results",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1386.097,
      "log": "[local path]",
      "log_excerpt": "{\"name\":\"Tennis Web\",\"url\":\"https://github.com/Motoki0705/tennis-lab/actions/runs/50512536447\",\"headSha\":\"2e5da2b892e1f8bd50c8dfece20e165d4f3c27c5\",\"status\":\"completed\",\"conclusion\":\"failure\",\"failures\":[\"frontend\"]}\nb.com/Motoki0705/tennis-lab/actions/runs/50512539403\",\"headSha\":\"2e5da2b892e1f8bd50c8dfece20e165d4f3c27c5\",\"status\":\"completed\",\"conclusion\":\"failure\",\"failures\":[\"PostgreSQL analytics integration tests\",\"System dependency tests\",\"CPU tests (5)\",\"CPU tests (4)\",\"CPU tests (2)\",\"CPU tests (0)\",\"CPU tests (3)\",\"CPU tests (7)\",\"CPU tests (1)\",\"CPU tests (9)\",\"CPU tests (8)\",\"CPU tests (6)\",\"Python\"]}"
    }
  ]
}
