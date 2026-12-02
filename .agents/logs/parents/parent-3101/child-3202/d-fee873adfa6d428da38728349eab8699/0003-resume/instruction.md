## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T234640Z_f91463be9a5d_pr3219-codex-rust-headers",
      "name": "pr3219-codex-rust-headers",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1207.383,
      "log": "[local path]",
      "log_excerpt": "snapshot assertion for 'status_snapshot_truncates_in_narrow_terminal' failed in line 1608\nStopped on the first failure. Run `cargo insta test` to run all snapshots.\nsnapshot assertion for 'status_server_auth_not_required' failed in line 798\nStopped on the first failure. Run `cargo insta test` to run all snapshots.\nsnapshot assertion for 'transcript_overlay_status_rate_limit_refresh' failed in line 1914\nStopped on the first failure. Run `cargo insta test` to run all snapshots.\nsnapshot assertion for 'update_picker_selected_28x12' failed in line 363\nStopped on the first failure. Run `cargo insta test` to run all snapshots.\nsnapshot assertion for 'update_prompt_modal' failed in line 301\nfailures:\ntest result: FAILED. 5721 passed; 44 failed; 4 ignored; 0 measured; 0 filtered out; finished in 317.86s\nerror: test failed, to rerun pass `-p codex-tui --lib`"
    },
    {
      "job_id": "20261202T000012Z_e192d5856339_pr3219-codex-rust-release-tests",
      "name": "pr3219-codex-rust-release-tests",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 395.969,
      "log": "[local path]",
      "log_excerpt": "snapshot assertion for 'activity_shortcut_help_follows_runtime_binding' failed in line 447\nStopped on the first failure. Run `cargo insta test` to run all snapshots.\nsnapshot assertion for 'shortcut_help_above_wide' failed in line 192\nStopped on the first failure. Run `cargo insta test` to run all snapshots.\nsnapshot assertion for 'footer_mode_shortcut_overlay' failed in line 5235\nStopped on the first failure. Run `cargo insta test` to run all snapshots.\nsnapshot assertion for 'update_picker_selected_28x12' failed in line 363\nStopped on the first failure. Run `cargo insta test` to run all snapshots.\nsnapshot assertion for 'update_prompt_modal' failed in line 301\nfailures:\ntest result: FAILED. 5755 passed; 10 failed; 4 ignored; 0 measured; 0 filtered out; finished in 328.37s\nerror: test failed, to rerun pass `-p codex-tui --lib`"
    }
  ]
}
