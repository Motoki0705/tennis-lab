## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T175200Z_50058ed422b4_i3113-v6-full-verification",
      "name": "i3113-v6-full-verification",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 810.843,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise DeviceSelectionError(\nsrc.utils.device.DeviceSelectionError: Explicit CUDA device 'cuda:0' was requested, but CUDA is unavailable."
    },
    {
      "job_id": "20261201T175203Z_a3c31660c7cd_i3113-prepush-integrated",
      "name": "i3113-prepush-integrated",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 442.308,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 59%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 285 passed in 223.57s (0:03:43) ========================\nPre-push pytest exited 0 in 228.20s"
    }
  ]
}
