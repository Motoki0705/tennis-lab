## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T143154Z_856f5d37a468_rl-readiness-4370-sft-batch2",
      "name": "rl-readiness-4370-sft-batch2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 9863.506,
      "log": "[local path]",
      "log_excerpt": "{\n  \"schema_version\": 1,\n  \"action\": \"download\",\n  \"rclone_config\": \"[local path]",\n  \"source\": \"gdrive:tennis_lab/operations/meiji-ia/rl-readiness-4370/20261211T142748Z-6200/job.log\",\n  \"destination\": \"[local path]",\n  \"status\": \"completed\",\n  \"dry_run\": false,\n  \"verified\": true\n}\n779275852022693}, \"generated_tokens\": 6010870, \"full_hours\": {\"point\": 7.526891240898731, \"low\": 4.826030550519244, \"high\": 11.118894365423355}}, \"epoch-03\": {\"pilot_seconds\": {\"generation\": 1502.4842512151226, \"entropy\": 997.0297508910298, \"scoring\": 10.440794820897281}, \"generated_tokens\": 5790485, \"full_hours\": {\"point\": 7.288112800571647, \"low\": 4.899041521329471, \"high\": 11.094256089118991}}}\nVerified LSF 4303 records: [local path]"
    },
    {
      "job_id": "20261211T143049Z_bdf6e8b946d7_rl-readiness-4370-verify-batch2",
      "name": "rl-readiness-4370-verify-batch2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 237.58,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_audit.py ......                      [ 60%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 68%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 279 passed in 233.24s (0:03:53) ========================\nPre-push pytest exited 0 in 237.42s"
    }
  ]
}
