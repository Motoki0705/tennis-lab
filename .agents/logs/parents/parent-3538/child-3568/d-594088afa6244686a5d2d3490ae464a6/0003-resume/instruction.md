## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261206T035104Z_12f59ae6a372_3671-r1-prepush",
      "name": "3671-r1-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 240.447,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_contracts.py ....................... [ 66%]\n.....................                                                    [ 72%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 72%]\ntests/integration/github/test_automation_config.py ..................... [ 78%]\n.............                                                            [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 88%]\n.......                                                                  [ 90%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 358 passed in 235.76s (0:03:55) ========================\nPre-push pytest exited 0 in 240.27s"
    },
    {
      "job_id": "20261206T035104Z_2863d583e153_3671-r1-playback",
      "name": "3671-r1-playback",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 56.499,
      "log": "[local path]",
      "log_excerpt": "Running 1 test using 1 worker\n\n(node:3336584) Warning: The 'NO_COLOR' env is ignored due to the 'FORCE_COLOR' env being set.\n(Use `node --trace-warnings ...` to show where the warning was created)\n\n  ✓  1 tests/browser-auth/real-match.spec.ts:79:1 › a summary point opens and plays its consented video from the API host (37.0s)\n[WebServer] INFO:     Shutting down\n[WebServer] INFO:     Waiting for application shutdown.\n[WebServer] INFO:     Application shutdown complete.\n[WebServer] INFO:     Finished server process [3329334]\n\n  1 passed (52.5s)"
    }
  ]
}
