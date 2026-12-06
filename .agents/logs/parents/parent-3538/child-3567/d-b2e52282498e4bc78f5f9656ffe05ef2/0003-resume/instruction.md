## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261206T075220Z_af02406f0176_web-3567-acceptance-verified",
      "name": "web-3567-acceptance-verified",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 132.573,
      "log": "[local path]",
      "log_excerpt": "    Error Context: ../../../outputs/issue-3567/verified/v6-V6-summary-comparison-pc/error-context.md\n    Error: expect(locator).toContainText(expected) failed\n    Error Context: ../../../outputs/issue-3567/verified/v6-V6-summary-comparison-sp/error-context.md\n  2 failed"
    },
    {
      "job_id": "20261206T075202Z_7eda658441cd_web-3567-prepush-verified",
      "name": "web-3567-prepush-verified",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 260.571,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 289 passed in 255.76s (0:04:15) ========================\nPre-push pytest exited 0 in 260.41s"
    }
  ]
}
