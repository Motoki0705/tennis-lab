## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261219T170929Z_d50113a698ba_tl4781-prepush-r2",
      "name": "tl4781-prepush-r2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 247.803,
      "log": "[local path]",
      "log_excerpt": "...............................                                          [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n================= 289 passed, 6 warnings in 242.43s (0:04:02) ==================\nPre-push pytest exited 0 in 247.64s"
    },
    {
      "job_id": "20261219T170929Z_9959cfd66109_tl4781-reviewed-r2",
      "name": "tl4781-reviewed-r2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1061.793,
      "log": "[local path]",
      "log_excerpt": "Starting compare-strict on 9210843525c0f2c35d69559db867bbbdbe29e5bc at 2026-12-20T02:17:38+09:00\ncompare-strict exit=0 elapsed=12s\nStarting auth-strict on 9210843525c0f2c35d69559db867bbbdbe29e5bc at 2026-12-20T02:17:50+09:00\nauth-strict exit=0 elapsed=227s\nGenerating best_estimate at 2026-12-20T02:21:37+09:00\nStarting compare-best_estimate on 9210843525c0f2c35d69559db867bbbdbe29e5bc at 2026-12-20T02:22:19+09:00\ncompare-best_estimate exit=0 elapsed=15s\nStarting auth-best_estimate on 9210843525c0f2c35d69559db867bbbdbe29e5bc at 2026-12-20T02:22:34+09:00\nauth-best_estimate exit=0 elapsed=259s\nStarting compare-strict-both on 9210843525c0f2c35d69559db867bbbdbe29e5bc at 2026-12-20T02:26:53+09:00\ncompare-strict-both exit=0 elapsed=16s\nRemoved and checked tl4781-evidence-r2 container and volume. No network created."
    }
  ]
}
