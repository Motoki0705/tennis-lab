## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261220T080940Z_702fa461febb_i4854-v1-budget-4649",
      "name": "i4854-v1-budget-4649",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 343.509,
      "log": "[local path]",
      "log_excerpt": "jq: error: syntax error, unexpected label, expecting IDENT or __loc__ (Unix shell quoting issues?) at <top-level>, line 1:\njq: 1 compile error"
    },
    {
      "job_id": "20261220T080940Z_6782c448ed59_i4854-prepush-71ad951fc",
      "name": "i4854-prepush-71ad951fc",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 482.672,
      "log": "[local path]",
      "log_excerpt": "...............................                                          [ 45%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 48%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 59%]\n.....................                                                    [ 69%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 69%]\ntests/e2e/development/test_license_documents.py ........................ [ 80%]\n.......                                                                  [ 84%]\ntests/e2e/development/test_readme_layout.py ............................ [ 97%]\n.....                                                                    [100%]\n\n======================= 210 passed in 368.41s (0:06:08) ========================\nPre-push pytest exited 0 in 374.93s"
    }
  ]
}
