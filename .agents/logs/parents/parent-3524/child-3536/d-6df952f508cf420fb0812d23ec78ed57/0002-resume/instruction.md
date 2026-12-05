## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T061346Z_5e114dde8816_i3536-prepush",
      "name": "i3536-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 226.573,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: deletions outside the canonical migration: {'src.tennis_scene.clip_studio.app', 'src.tennis_scene.clip_studio.render'}\ntests/e2e/development/test_architecture_boundaries.py:1971: AssertionError\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_removed_modules_have_no_forwarding_path_or_owned_reference\n================== 1 failed, 289 passed in 222.35s (0:03:42) ==================="
    }
  ]
}
