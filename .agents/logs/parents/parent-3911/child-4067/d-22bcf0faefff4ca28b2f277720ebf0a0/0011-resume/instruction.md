## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T174041Z_f135d9199c11_i4067-main-registry-prepush-publish",
      "name": "i4067-main-registry-prepush-publish",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 338.298,
      "log": "[local path]",
      "log_excerpt": ".....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 278 passed in 214.82s (0:03:34) ========================\nPre-push pytest exited 0 in 218.86s\nTo github.com:Motoki0705/tennis-lab.git\n   f3854a647..cc0a1a886  cc0a1a88664227cdf8105a31ec5936b96335f581 -> codex/parent-3911-issue-4067-primary\nhttps://github.com/Motoki0705/tennis-lab/pull/4081"
    }
  ]
}
