## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261206T083618Z_6ece0073d40c_web-3567-review1-verify",
      "name": "web-3567-review1-verify",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 592.815,
      "log": "[local path]",
      "log_excerpt": "  ✓   58 [sp] › tests/browser/screens.spec.ts:92:3 › list renders without console errors (1.3s)\n  ✓   59 [sp] › tests/browser/screens.spec.ts:92:3 › summary renders without console errors (2.2s)\n  ✓   60 [sp] › tests/browser/screens.spec.ts:92:3 › court renders without console errors (1.9s)\n  ✓   61 [sp] › tests/browser/screens.spec.ts:92:3 › strokes renders without console errors (2.6s)\n  ✓   62 [sp] › tests/browser/screens.spec.ts:92:3 › zones renders without console errors (1.7s)\n  ✓   63 [sp] › tests/browser/screens.spec.ts:92:3 › positions renders without console errors (2.0s)\n  ✓   64 [sp] › tests/browser/screens.spec.ts:92:3 › points renders without console errors (1.5s)\n  ✓   81 [sp] › tests/browser/viz.spec.ts:76:3 › court part draws in 3D without console errors (1.9s)\n  ✓   82 [sp] › tests/browser/viz.spec.ts:76:3 › trajectories part draws in 3D without console errors (2.1s)\n  ✓   83 [sp] › tests/browser/viz.spec.ts:76:3 › serve part draws in 3D without console errors (1.9s)\n  ✓   84 [sp] › tests/browser/viz.spec.ts:76:3 › positions part draws in 3D without console errors (2.0s)\n  ✓   85 [sp] › tests/browser/viz.spec.ts:76:3 › pose part draws in 3D without console errors (1.9s)"
    },
    {
      "job_id": "20261206T083618Z_fdc167430ee3_web-3567-review1-prepush",
      "name": "web-3567-review1-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 283.025,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 289 passed in 277.68s (0:04:37) ========================\nPre-push pytest exited 0 in 282.84s"
    }
  ]
}
