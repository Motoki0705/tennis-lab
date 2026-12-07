## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T073332Z_e4b037c59ec3_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 70.597,
      "log": "[local path]",
      "log_excerpt": ".......................                                                  [ 53%]\ntests/e2e/development/test_architecture_boundaries.py ....               [ 55%]\ntests/e2e/development/test_ci_test_lanes.py ............                 [ 60%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 60%]\ntests/e2e/development/test_license_documents.py ........................ [ 71%]\n.......                                                                  [ 74%]\ntests/e2e/development/test_readme_layout.py ............................ [ 85%]\n.....                                                                    [ 88%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================== 235 passed in 67.70s (0:01:07) ========================\nPre-push pytest exited 0 in 70.45s"
    }
  ]
}
