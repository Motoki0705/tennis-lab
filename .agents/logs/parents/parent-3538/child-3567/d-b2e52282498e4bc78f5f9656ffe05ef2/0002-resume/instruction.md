## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261206T074255Z_50a5b072013c_web-3567-acceptance",
      "name": "web-3567-acceptance",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 164.218,
      "log": "[local path]",
      "log_excerpt": "✔ coverage and zone cells that disagree with complete position rows are errors (1.375225ms)\n✔ independently deserialized match and endpoint payloads agree, while stale and partial results fail (14.602638ms)\n✔ an older generation may lack serve cells entirely, but partial definitions are an error (1.25566ms)\n✔ point references, duplicate IDs and inconsistent missing reasons fail with the field named (3.303857ms)\n✔ a partial shot analysis fails instead of drawing empty charts (5.00132ms)\n✔ panel groups get their own visibility back even when a draw fails (1.15489ms)\n✔ prepareTrajectories rejects caller errors (2.215247ms)\nℹ fail 0\nℹ fail 0\n    Error: expect(locator).toBeVisible() failed\n    Error Context: ../../../outputs/issue-3567/demo-final/screens-the-summary-displa-1c6ce-nterval-behind-a-disclosure-pc/error-context.md\n  1 failed"
    },
    {
      "job_id": "20261206T074319Z_dd7e721c6df6_web-3567-prepush-final",
      "name": "web-3567-prepush-final",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 270.595,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\n================== 1 failed, 288 passed in 265.69s (0:04:25) ==================="
    }
  ]
}
