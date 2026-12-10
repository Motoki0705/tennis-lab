## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261210T032611Z_de6407126df8_issue-4033-main-verification",
      "name": "issue-4033-main-verification",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 653.554,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nFAILED tests/unit/scripts/tennis_web/test_prepare_match_analytics.py::test_prepare_keeps_the_created_docker_resources[foreign_volume]\n=================== 1 failed, 55 passed in 611.00s (0:10:10) ==================="
    }
  ]
}
