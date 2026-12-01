## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T114530Z_11ea2a009b01_i2961-review-implementation-verify",
      "name": "i2961-review-implementation-verify",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 436.05,
      "log": "[local path]",
      "log_excerpt": "============================= test session starts ==============================\nplatform linux -- Python 3.11.15, pytest-9.1.1, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 2 items\n\ntests/unit/utils/configuration/test_audit.py .                           [ 50%]\ntests/unit/utils/configuration/test_contracts.py .                       [100%]\n\n======================== 2 passed in 146.61s (0:02:26) =========================\nCLI_AUDIT_WALL_SECONDS 155.25"
    }
  ]
}
