## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T113656Z_005b74d97117_tennis-web-admin-cli-prepush",
      "name": "tennis-web-admin-cli-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 230.204,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 61%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 63%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 78%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 296 passed in 225.84s (0:03:45) ========================\nPre-push pytest exited 0 in 230.06s"
    },
    {
      "job_id": "20261205T113656Z_98ca7aece7be_tennis-web-admin-cli-verification",
      "name": "tennis-web-admin-cli-verification",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 175.911,
      "log": "[local path]",
      "log_excerpt": "ℹ fail 0\nℹ fail 0\n  ✓   1 [pc] › tests/browser/screens.spec.ts:20:3 › list renders without console errors (1.1s)\n  ✓   2 [pc] › tests/browser/screens.spec.ts:20:3 › summary renders without console errors (1.6s)\n  ✓   3 [pc] › tests/browser/screens.spec.ts:20:3 › court renders without console errors (1.1s)\n  ✓   4 [pc] › tests/browser/screens.spec.ts:20:3 › points renders without console errors (1.2s)\n  ✓   7 [sp] › tests/browser/screens.spec.ts:20:3 › list renders without console errors (1.0s)\n  ✓   8 [sp] › tests/browser/screens.spec.ts:20:3 › summary renders without console errors (1.6s)\n  ✓   9 [sp] › tests/browser/screens.spec.ts:20:3 › court renders without console errors (1.2s)\n  ✓  10 [sp] › tests/browser/screens.spec.ts:20:3 › points renders without console errors (1.2s)"
    }
  ]
}
