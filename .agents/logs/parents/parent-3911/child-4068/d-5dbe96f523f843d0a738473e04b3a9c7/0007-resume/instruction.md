## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T154124Z_800a87f1b0d9_i4068-final-pins-prepush-and-push",
      "name": "i4068-final-pins-prepush-and-push",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 251.922,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 278 passed in 240.92s (0:04:00) ========================\nPre-push pytest exited 0 in 246.12s\nTo github.com:Motoki0705/tennis-lab.git\n   3e6d45568..92bf57612  92bf5761256358c88ed33f99c25734a833be5e24 -> codex/parent-3911-issue-4068-primary"
    },
    {
      "job_id": "20261209T154241Z_8ae1d6ec249c_i4068-publish-and-verify-mvp-E",
      "name": "i4068-publish-and-verify-mvp-E",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 184.335,
      "log": "[local path]",
      "log_excerpt": "E verification failed for m2-a1-e03"
    }
  ]
}
