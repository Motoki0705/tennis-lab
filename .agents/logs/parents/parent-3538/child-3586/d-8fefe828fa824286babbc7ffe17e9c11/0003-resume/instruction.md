## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T111721Z_81c4b274da9f_v6-reviewed-final-build",
      "name": "v6-reviewed-final-build",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 220.199,
      "log": "[local path]",
      "log_excerpt": "  \"mode\": \"reviewed_sequence\",\n  \"statistics_version\": \"analytics_statistics.v13\",\n  \"snapshot_count\": 1646\n}\n{\n  \"metric_cells\": 1646,\n  \"matching_cells\": 1646,\n  \"winners_matching_evaluation\": 69,\n  \"terminal_causes_matching_evaluation\": 26,\n  \"losses_counted_points\": 26,\n  \"losses_excluded_points\": 43\n}"
    },
    {
      "job_id": "20261205T111944Z_95c1bf58eff4_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 233.932,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 290 passed in 229.52s (0:03:49) ========================\nPre-push pytest exited 0 in 233.77s"
    }
  ]
}
