## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T090122Z_d7bbeaf86603_entropy-4336-prepush",
      "name": "entropy-4336-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 244.539,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 29%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 33%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 47%]\n.....................                                                    [ 60%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 60%]\ntests/e2e/development/test_license_documents.py ........................ [ 75%]\n.......                                                                  [ 79%]\ntests/e2e/development/test_readme_layout.py ............................ [ 96%]\n.....                                                                    [100%]\n\n======================= 163 passed in 239.69s (0:03:59) ========================\nPre-push pytest exited 0 in 244.37s"
    },
    {
      "job_id": "20261211T090034Z_39fd972ec7a5_entropy-4336-bootstrap",
      "name": "entropy-4336-bootstrap",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 494.937,
      "log": "[local path]",
      "log_excerpt": "ended(4288): Wait condition satisfied\n4288 RUN -\n82051368c1731099959cc6b142f84085132eb1c1f05b0b66b1649230686d4bb7  -\ntail: cannot open '[local path]' for reading: No such file or directory"
    }
  ]
}
