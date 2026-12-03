## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T150109Z_2071196701a8_c22-review-primary-main-prepush",
      "name": "c22-review-primary-main-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 220.159,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 99 items\n\ntests/e2e/development/test_architecture_boundaries.py .................. [ 18%]\n..............................                                           [ 48%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 54%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 77%]\n.....................                                                    [ 98%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [100%]\n\n======================== 99 passed in 215.79s (0:03:35) ========================\nPre-push pytest exited 0 in 219.99s"
    }
  ]
}
