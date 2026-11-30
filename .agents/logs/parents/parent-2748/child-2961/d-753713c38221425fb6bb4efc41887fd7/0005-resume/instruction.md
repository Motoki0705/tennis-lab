## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T060312Z_6160955ec661_i2961-cli-contract-audit-v2",
      "name": "i2961-cli-contract-audit-v2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 130.546,
      "log": "[local path]",
      "log_excerpt": "configfile: pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 2 items\n\ntests/unit/utils/configuration/test_audit.py .                           [ 50%]\ntests/unit/utils/configuration/test_contracts.py .                       [100%]\n\n============================= slowest 2 durations ==============================\n31.42s call     tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\n\n(1 durations < 0.005s hidden.  Use -vv to show these durations.)\n======================== 2 passed in 122.74s (0:02:02) ========================="
    }
  ]
}
