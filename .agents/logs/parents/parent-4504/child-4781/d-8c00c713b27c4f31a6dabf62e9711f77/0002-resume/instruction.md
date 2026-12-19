## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261219T162059Z_c82439e46947_tl4781-prepush",
      "name": "tl4781-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 302.71,
      "log": "[local path]",
      "log_excerpt": "...............................                                          [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n================= 289 passed, 6 warnings in 294.02s (0:04:54) ==================\nPre-push pytest exited 0 in 302.48s"
    },
    {
      "job_id": "20261219T162059Z_2ee23273d403_tl4781-reviewed",
      "name": "tl4781-reviewed",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1077.561,
      "log": "[local path]",
      "log_excerpt": "Starting compare-strict on 2e5da2b892e1f8bd50c8dfece20e165d4f3c27c5 at 2026-12-20T01:29:33+09:00\ncompare-strict exit=0 elapsed=12s\nStarting auth-strict on 2e5da2b892e1f8bd50c8dfece20e165d4f3c27c5 at 2026-12-20T01:29:45+09:00\nauth-strict exit=0 elapsed=228s\nGenerating best_estimate at 2026-12-20T01:33:33+09:00\nStarting compare-best_estimate on 2e5da2b892e1f8bd50c8dfece20e165d4f3c27c5 at 2026-12-20T01:34:15+09:00\ncompare-best_estimate exit=0 elapsed=15s\nStarting auth-best_estimate on 2e5da2b892e1f8bd50c8dfece20e165d4f3c27c5 at 2026-12-20T01:34:30+09:00\nauth-best_estimate exit=0 elapsed=252s\nStarting compare-strict-both on 2e5da2b892e1f8bd50c8dfece20e165d4f3c27c5 at 2026-12-20T01:38:42+09:00\ncompare-strict-both exit=0 elapsed=13s\nRemoved and checked tl4781-evidence-r1 container and volume. No network created."
    }
  ]
}
