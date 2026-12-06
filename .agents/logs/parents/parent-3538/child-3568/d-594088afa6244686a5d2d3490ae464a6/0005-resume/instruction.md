## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261206T041121Z_7994ca7ddd48_3671-main-prepush",
      "name": "3671-main-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 223.91,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_contracts.py ....................... [ 66%]\n.....................                                                    [ 72%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 72%]\ntests/integration/github/test_automation_config.py ..................... [ 78%]\n.............                                                            [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 88%]\n.......                                                                  [ 90%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 357 passed in 219.41s (0:03:39) ========================\nPre-push pytest exited 0 in 223.74s"
    },
    {
      "job_id": "20261206T041121Z_b373a7263a9e_3671-main-v6-playback",
      "name": "3671-main-v6-playback",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 67.378,
      "log": "[local path]",
      "log_excerpt": "(node:3540264) Warning: The 'NO_COLOR' env is ignored due to the 'FORCE_COLOR' env being set.\n(Use `node --trace-warnings ...` to show where the warning was created)\n\n  ✓  1 tests/browser-auth/real-match.spec.ts:66:1 › the selected point and its list row use one match response (16.9s)\n\n  ✓  2 tests/browser-auth/real-match.spec.ts:97:1 › a summary point opens and plays its consented video from the API host (32.0s)\n[WebServer] INFO:     Shutting down\n[WebServer] INFO:     Waiting for application shutdown.\n[WebServer] INFO:     Application shutdown complete.\n[WebServer] INFO:     Finished server process [3536438]\n\n  2 passed (1.1m)"
    }
  ]
}
