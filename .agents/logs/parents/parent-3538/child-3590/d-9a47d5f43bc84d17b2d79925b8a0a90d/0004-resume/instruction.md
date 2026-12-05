## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T135410Z_d7c54b254e49_v6-shot-review1",
      "name": "v6-shot-review1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 51.119,
      "log": "[local path]",
      "log_excerpt": "    \"value_kinds\": {\n      \"interval\": 205,\n      \"reference\": 96,\n      \"unavailable\": 189\n    },\n    \"volley_center\": 1,\n    \"zone_missing_by_reason\": {\n      \"contact_coordinates_missing\": 1,\n      \"contact_zone_boundary_spanned\": 91\n    }\n  }\n}"
    },
    {
      "job_id": "20261205T135410Z_6c7dd317b816_prepush-shot-review1",
      "name": "prepush-shot-review1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 253.54,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 290 passed in 248.24s (0:04:08) ========================\nPre-push pytest exited 0 in 253.34s"
    }
  ]
}
