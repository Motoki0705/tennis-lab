## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T045455Z_4697d54e3d64_corpus-3145-expansion-prepush",
      "name": "corpus-3145-expansion-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 70.921,
      "log": "[local path]",
      "log_excerpt": "skip shared-memory-ci-scope (no matching change)\n============================= test session starts ==============================\nplatform linux -- Python 3.11.15, pytest-9.2.0, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 4 items\n\ntests/e2e/development/test_architecture_boundaries.py ....               [100%]\n\n========================= 4 passed in 67.53s (0:01:07) =========================\nPre-push pytest exited 0 in 70.70s"
    }
  ]
}
