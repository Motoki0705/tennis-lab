## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T143005Z_97b6f24ac6f7_i4068-resume-pinned-m2",
      "name": "i4068-resume-pinned-m2",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1129.083,
      "log": "[local path]",
      "log_excerpt": "at\": \"2026-12-09T14:36:13.726295+00:00\", \"details\": [\"model.safetensors-00001-of-00002.safetensors at 3513553573: curl 28: curl: (28) Operation timed out after 240002 milliseconds with 13815953 out of 16777216 bytes received\", \"model.safetensors-00002-of-00002.safetensors at 2085131123: curl 28: curl: (28) Operation timed out after 240002 milliseconds with 8955172 out of 16777216 bytes received\"]}\n \"at\": \"2026-12-09T14:43:02.261247+00:00\", \"details\": [\"model.safetensors-00002-of-00002.safetensors at 2169017203: curl 28: curl: (28) Operation timed out after 240002 milliseconds with 6939586 out of 16777216 bytes received\", \"model.safetensors-00001-of-00002.safetensors at 4335637157: curl 28: curl: (28) Operation timed out after 240002 milliseconds with 287170 out of 16777216 bytes received\"]}\n{\"attempt\": 3, \"state\": \"transfer_failed\", \"at\": \"2026-12-09T14:48:54.880943+00:00\", \"details\": [\"model.safetensors-00001-of-00002.safetensors at 4536963749: curl 56: curl: (56) Recv failure: Connection reset by peer\", \"model.safetensors-00002-of-00002.safetensors at 2638779251: curl 28: curl: (28) Operation timed out after 240002 milliseconds with 2089779 out of 16777216 bytes received\"]}"
    },
    {
      "job_id": "20261209T143632Z_a2ea60364ca3_i4068-audited-prepush-and-push",
      "name": "i4068-audited-prepush-and-push",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 271.05,
      "log": "[local path]",
      "log_excerpt": ".......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 278 passed in 257.81s (0:04:17) ========================\nPre-push pytest exited 0 in 263.13s\nremote: \nremote: Create a pull request for 'codex/parent-3911-issue-4068-primary' on GitHub by visiting:        \nremote:      https://github.com/Motoki0705/tennis-lab/pull/new/codex/parent-3911-issue-4068-primary        \nremote: \nTo github.com:Motoki0705/tennis-lab.git\n * [new branch]          3e6d455681345af37623c9f7140d00393a7d2ca9 -> codex/parent-3911-issue-4068-primary"
    }
  ]
}
