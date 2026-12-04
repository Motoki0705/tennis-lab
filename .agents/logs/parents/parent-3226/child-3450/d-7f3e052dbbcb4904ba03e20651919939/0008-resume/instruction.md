## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T183407Z_e2fef11a0d1b_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 228.712,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_audit.py ......                      [ 32%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 46%]\n.....................                                                    [ 59%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 60%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 60%]\ntests/e2e/development/test_license_documents.py ........................ [ 75%]\n.......                                                                  [ 79%]\ntests/e2e/development/test_readme_layout.py ............................ [ 96%]\n.....                                                                    [100%]\n\n======================= 164 passed in 224.56s (0:03:44) ========================\nPre-push pytest exited 0 in 228.56s"
    }
  ]
}
