## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261213T050908Z_c815be0a102e_i4570-ci-4651-59817bf95",
      "name": "i4570-ci-4651-59817bf95",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1459.828,
      "log": "[local path]",
      "log_excerpt": "pr 49070126481 59817bf95813d272be9aafea512ba069cd1f3d73 failure 1\npr collection failures 8 across shards {11: 8}\npr PostgreSQL failure ['tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows']\npr non-shard jobs {'Check record-only paths': 'success', 'Lint': 'success', 'PostgreSQL analytics integration tests': 'failure', 'CPU lane plan': 'success'}\npr shards 11 results 27534 counts {'passed': 27211, 'failed': 208, 'skipped': 115} issues []\nmain 49070128929 eed23b73710fed8384cb1f393bd9e2e0dd8fab25 failure 1\nmain collection failures 8 across shards {11: 8}\nmain PostgreSQL failure ['tests/integration/tennis_scene/analytics/test_postgres.py::test_cli_query_and_scoped_exports_agree_with_the_persisted_rows']\nmain non-shard jobs {'Check record-only paths': 'success', 'Lint': 'success', 'PostgreSQL analytics integration tests': 'failure', 'CPU lane plan': 'success'}\nmain shards 11 results 27551 counts {'passed': 27228, 'failed': 208, 'skipped': 115} issues []\nNew collection failures [] main only [] new PostgreSQL []\nPR failures 208 main failures 208 common 208 PR only 0 main only 0 new job failures {}"
    }
  ]
}
