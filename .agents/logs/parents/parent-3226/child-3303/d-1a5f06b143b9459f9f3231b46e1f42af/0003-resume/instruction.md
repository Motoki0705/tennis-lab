## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T131530Z_0e02cd4c791d_i3303-prepush",
      "name": "i3303-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 172.618,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 59%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 286 passed in 168.69s (0:02:48) ========================\nPre-push pytest exited 0 in 172.52s"
    },
    {
      "job_id": "20261203T131530Z_4b615abdffc7_i3303-fixed-seven-replay",
      "name": "i3303-fixed-seven-replay",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 388.74,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise FileNotFoundError(\nFileNotFoundError: DINO git submodule is not initialized. Run: git submodule update --init third_party/DINO (missing: [local path], [local path])"
    }
  ]
}
