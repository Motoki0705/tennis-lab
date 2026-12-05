## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T115514Z_3f4d92039d36_v6-reviewed-round1-build",
      "name": "v6-reviewed-round1-build",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 223.64,
      "log": "[local path]",
      "log_excerpt": "\n[WebServer] (node:2804563) Warning: The 'NO_COLOR' env is ignored due to the 'FORCE_COLOR' env being set.\n[WebServer] (Use `node --trace-warnings ...` to show where the warning was created)\n(node:2805837) Warning: The 'NO_COLOR' env is ignored due to the 'FORCE_COLOR' env being set.\n(Use `node --trace-warnings ...` to show where the warning was created)\n[WebServer] (node:2806937) Warning: The 'NO_COLOR' env is ignored due to the 'FORCE_COLOR' env being set.\n[WebServer] (Use `node --trace-warnings ...` to show where the warning was created)\n[WebServer] (node:2809233) Warning: The 'NO_COLOR' env is ignored due to the 'FORCE_COLOR' env being set.\n[WebServer] (Use `node --trace-warnings ...` to show where the warning was created)\n  ✓  1 tests/browser/reviewed.spec.ts:4:1 › confirmed ledger wins are visible in both views (5.7s)\n\n  1 passed (14.7s)"
    },
    {
      "job_id": "20261205T115514Z_e8feeb3f2179_v6-reviewed-round1-regression",
      "name": "v6-reviewed-round1-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 157.116,
      "log": "[local path]",
      "log_excerpt": "ℹ fail 0\nℹ fail 0\n  ✓   1 [pc] › tests/browser/screens.spec.ts:20:3 › list renders without console errors (1.0s)\n  ✓   2 [pc] › tests/browser/screens.spec.ts:20:3 › summary renders without console errors (1.5s)\n  ✓   3 [pc] › tests/browser/screens.spec.ts:20:3 › court renders without console errors (1.1s)\n  ✓   4 [pc] › tests/browser/screens.spec.ts:20:3 › points renders without console errors (1.2s)\n  ✓   7 [sp] › tests/browser/screens.spec.ts:20:3 › list renders without console errors (1.0s)\n  ✓   8 [sp] › tests/browser/screens.spec.ts:20:3 › summary renders without console errors (1.4s)\n  ✓   9 [sp] › tests/browser/screens.spec.ts:20:3 › court renders without console errors (1.1s)\n  ✓  10 [sp] › tests/browser/screens.spec.ts:20:3 › points renders without console errors (1.1s)"
    },
    {
      "job_id": "20261205T115514Z_5493457e5f28_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 231.776,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 290 passed in 227.38s (0:03:47) ========================\nPre-push pytest exited 0 in 231.62s"
    }
  ]
}
