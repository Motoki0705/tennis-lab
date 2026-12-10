## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T012154Z_153080b9e2c1_i3786-annotation-root-prepush",
      "name": "i3786-annotation-root-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 221.565,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 60%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 278 passed in 216.90s (0:03:36) ========================\nPre-push pytest exited 0 in 221.30s"
    },
    {
      "job_id": "20261209T012154Z_fab9694303cf_i3786-external-ball-registration",
      "name": "i3786-external-ball-registration",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1325.881,
      "log": "[local path]",
      "log_excerpt": "{\"checked_registration_inputs\": 19, \"producer\": \"906d7cd1b83a6313aeee9d83005fb5b1a23a8f96\"}\n{\"clip\": \"clip_000\", \"plan_sha256\": \"ee86dbee9e676ec484b7723bca41e2e98c0a5fce8998a9bf4dc968308c2d7303\", \"frames\": {\"cam0\": 356, \"cam1\": 356, \"cam2\": 356, \"cam3\": 356}, \"model\": \"gpt-6.1-sol\", \"effort\": \"max\"}\n{\"clip\": \"clip_001\", \"plan_sha256\": \"4750238fa80b8ae17549647eada46925978de76363613b556dce6d8a8f63138b\", \"frames\": {\"cam0\": 561, \"cam1\": 561, \"cam2\": 561, \"cam3\": 561}, \"model\": \"gpt-6.1-sol\", \"effort\": \"max\"}\n{\"clip\": \"clip_033\", \"plan_sha256\": \"6db750fd81fe2998d0c397383c85827f8ed85935ac5d55a2ed85e1d3f3495af3\", \"frames\": {\"cam0\": 415, \"cam1\": 415, \"cam2\": 415, \"cam3\": 415}, \"model\": \"gpt-6.1-sol\", \"effort\": \"max\"}\n256\": \"4750238fa80b8ae17549647eada46925978de76363613b556dce6d8a8f63138b\", \"frames\": {\"cam0\": 561, \"cam1\": 561, \"cam2\": 561, \"cam3\": 561}, \"model\": \"gpt-6.1-sol\", \"effort\": \"max\"}, \"clip_033\": {\"plan_sha256\": \"6db750fd81fe2998d0c397383c85827f8ed85935ac5d55a2ed85e1d3f3495af3\", \"frames\": {\"cam0\": 415, \"cam1\": 415, \"cam2\": 415, \"cam3\": 415}, \"model\": \"gpt-6.1-sol\", \"effort\": \"max\"}}, \"codex_turns\": 0}"
    }
  ]
}
