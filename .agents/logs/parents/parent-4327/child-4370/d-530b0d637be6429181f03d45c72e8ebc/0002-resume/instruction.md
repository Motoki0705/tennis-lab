## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T105710Z_63a56732541c_rl-readiness-4370-baseline",
      "name": "rl-readiness-4370-baseline",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3828.031,
      "log": "[local path]",
      "log_excerpt": "{\n  \"schema_version\": 1,\n  \"action\": \"download\",\n  \"rclone_config\": \"[local path]",\n  \"source\": \"gdrive:tennis_lab/operations/meiji-ia/rl-readiness-4370/20261211T104737Z-c4fd/job.log\",\n  \"destination\": \"[local path]",\n  \"status\": \"completed\",\n  \"dry_run\": false,\n  \"verified\": true\n}\nsubmitted\", \"at\": \"2026-12-11T10:47:37Z\"}, {\"state\": \"preflight\", \"at\": \"2026-12-11T10:50:04Z\"}, {\"state\": \"running\", \"at\": \"2026-12-11T10:50:25Z\"}, {\"state\": \"finalizing\", \"at\": \"2026-12-11T11:49:03Z\"}, {\"state\": \"completed\", \"at\": \"2026-12-11T11:49:03Z\"}], \"outputs\": {\"drive_path\": \"outputs/event_vlm/rl-readiness/pilot-m2-baseline/20261211T104737Z-c4fd\", \"last_saved_at\": \"2026-12-11T11:49:06Z\"}}\nVerified baseline records: [local path]"
    },
    {
      "job_id": "20261211T105915Z_d4b74e32399b_rl-readiness-4370-prepush-integration",
      "name": "rl-readiness-4370-prepush-integration",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 225.434,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 60%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 278 passed in 221.35s (0:03:41) ========================\nPre-push pytest exited 0 in 225.28s"
    }
  ]
}
