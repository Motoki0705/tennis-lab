## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T110040Z_1cdbb778d051_tennis-web-auth-round1-verification",
      "name": "tennis-web-auth-round1-verification",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 187.982,
      "log": "[local path]",
      "log_excerpt": "ℹ fail 0\nℹ fail 0\n  ✓   1 [pc] › tests/browser/screens.spec.ts:20:3 › list renders without console errors (1.1s)\n  ✓   2 [pc] › tests/browser/screens.spec.ts:20:3 › summary renders without console errors (1.7s)\n  ✓   3 [pc] › tests/browser/screens.spec.ts:20:3 › court renders without console errors (1.2s)\n  ✓   4 [pc] › tests/browser/screens.spec.ts:20:3 › points renders without console errors (1.2s)\n  ✓   7 [sp] › tests/browser/screens.spec.ts:20:3 › list renders without console errors (1.1s)\n  ✓   8 [sp] › tests/browser/screens.spec.ts:20:3 › summary renders without console errors (1.7s)\n  ✓   9 [sp] › tests/browser/screens.spec.ts:20:3 › court renders without console errors (1.2s)\n  ✓  10 [sp] › tests/browser/screens.spec.ts:20:3 › points renders without console errors (1.4s)"
    },
    {
      "job_id": "20261205T110041Z_982f7b378b51_tennis-web-auth-round1-prepush",
      "name": "tennis-web-auth-round1-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 283.571,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 290 passed in 278.33s (0:04:38) ========================\nPre-push pytest exited 0 in 283.41s"
    }
  ]
}
