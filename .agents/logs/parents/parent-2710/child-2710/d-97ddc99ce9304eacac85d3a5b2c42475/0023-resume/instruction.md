## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T005436Z_966f17122561_court-weather-sun-prepush-a0-production-results",
      "name": "court-weather-sun-prepush-a0-production-results",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 261.694,
      "log": "[local path]",
      "log_excerpt": "........................................................................ [ 48%]\n.........                                                                [ 52%]\ntests/e2e/development/test_architecture_boundaries.py .................. [ 61%]\n..............................                                           [ 75%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 78%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 89%]\n.....................                                                    [ 99%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 99%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [100%]\n\n======================= 212 passed in 255.73s (0:04:15) ========================\nPre-push pytest exited 0 in 261.44s"
    }
  ]
}
