## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T135547Z_774ee67aa552_3755-decisions-regression",
      "name": "3755-decisions-regression",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 0.136,
      "log": "[local path]",
      "log_excerpt": "local_jobs: resource admission failed: the pytest worker estimate exceeds the requested resources (memory_mib: 0 reserved + 7168 requested > 3072 limit)"
    },
    {
      "job_id": "20261207T135547Z_762c7a33b6cb_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 90.152,
      "log": "[local path]",
      "log_excerpt": "\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 15%]\n........................................................................ [ 53%]\n.......................                                                  [ 64%]\ntests/e2e/development/test_architecture_boundaries.py ....               [ 67%]\ntests/e2e/development/test_license_documents.py ........................ [ 79%]\n.......                                                                  [ 82%]\ntests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================== 194 passed in 86.45s (0:01:26) ========================\nPre-push pytest exited 0 in 89.90s"
    },
    {
      "job_id": "20261207T135547Z_80d30f460145_3755-confirm-sweep",
      "name": "3755-confirm-sweep",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 262.304,
      "log": "[local path]",
      "log_excerpt": "{\"attempt\": 1, \"wall\": 120.03, \"record_additions_3700\": 421, \"decision_remaining_3700\": [], \"remaining_parents\": 3, \"parent_error_3700\": null, \"worker_errors_3700\": [\"private_identifier\"], \"report\": {\"status\": \"partial\", \"stage\": \"worker_logs\", \"parent\": 3538, \"checked\": 3, \"error\": \"maintenance_budget_exhausted\", \"unchecked\": 89}, \"publication_error\": null, \"github\": {\"create\": 8, \"merge\": 8}}\n{\"attempt\": 2, \"wall\": 120.05, \"record_additions_3700\": 421, \"decision_remaining_3700\": [], \"remaining_parents\": 0, \"parent_error_3700\": null, \"worker_errors_3700\": [\"private_identifier\"], \"report\": {\"status\": \"partial\", \"stage\": \"inventory\", \"parent\": 3538, \"checked\": 0, \"error\": \"maintenance_budget_exhausted\", \"unchecked\": 92}, \"publication_error\": null, \"github\": {\"create\": 10, \"merge\": 10}}"
    },
    {
      "job_id": "20261207T135547Z_4a8ff0c9b6a5_3755-confirm-steady",
      "name": "3755-confirm-steady",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 115.931,
      "log": "[local path]",
      "log_excerpt": "{\"attempt\": 1, \"wall\": 40.637, \"record_additions_3700\": 0, \"decision_remaining_3700\": [], \"remaining_parents\": 0, \"parent_error_3700\": null, \"worker_errors_3700\": [], \"report\": {\"status\": \"completed\", \"stage\": \"finished\", \"parent\": 1204, \"checked\": 92, \"error\": null, \"unchecked\": 0}, \"publication_error\": null, \"github\": {}}\n{\"attempt\": 2, \"wall\": 0.694, \"record_additions_3700\": 0, \"decision_remaining_3700\": [], \"remaining_parents\": 0, \"parent_error_3700\": null, \"worker_errors_3700\": [], \"report\": {\"status\": \"completed\", \"stage\": \"finished\", \"parent\": 1204, \"checked\": 92, \"error\": null, \"unchecked\": 0}, \"publication_error\": null, \"github\": {}}\n{\"attempt\": 3, \"wall\": 0.676, \"record_additions_3700\": 0, \"decision_remaining_3700\": [], \"remaining_parents\": 0, \"parent_error_3700\": null, \"worker_errors_3700\": [], \"report\": {\"status\": \"completed\", \"stage\": \"finished\", \"parent\": 1204, \"checked\": 92, \"error\": null, \"unchecked\": 0}, \"publication_error\": null, \"github\": {}}"
    },
    {
      "job_id": "20261207T135547Z_b383e38e3026_3755-confirm-normal",
      "name": "3755-confirm-normal",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 107.47,
      "log": "[local path]",
      "log_excerpt": "{\"attempt\": 1, \"wall\": 45.207, \"record_additions_3700\": 429, \"decision_remaining_3700\": [], \"remaining_parents\": 6, \"parent_error_3700\": null, \"worker_errors_3700\": [\"private_identifier\"], \"report\": {\"error\": \"publication_failed\", \"parent\": 3700}, \"publication_error\": \"publication_failed\", \"github\": {\"create\": 3, \"merge\": 3}}"
    },
    {
      "job_id": "20261207T135547Z_78c30307f00d_3755-confirm-target",
      "name": "3755-confirm-target",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 50.906,
      "log": "[local path]",
      "log_excerpt": "{\"attempt\": 1, \"wall\": 37.333, \"record_additions_3700\": 421, \"decision_remaining_3700\": [], \"remaining_parents\": 1, \"parent_error_3700\": \"private_identifier\", \"worker_errors_3700\": [\"private_identifier\"], \"report\": {\"status\": \"failed\", \"stage\": \"finished\", \"parent\": 3700, \"checked\": 1, \"error\": \"publication_failed\", \"unchecked\": 0}, \"publication_error\": null, \"github\": {\"create\": 3, \"merge\": 3}}"
    }
  ]
}
