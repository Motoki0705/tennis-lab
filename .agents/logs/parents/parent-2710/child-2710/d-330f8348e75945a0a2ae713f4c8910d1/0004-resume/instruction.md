## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T013939Z_4ebfcac80f8a_i2710-r3dg-cu130-build-r3",
      "name": "i2710-r3dg-cu130-build-r3",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 355.859,
      "log": "[local path]",
      "log_excerpt": "warning: Failed to hardlink files; falling back to full copy. This may lead to degraded performance.\nTraceback (most recent call last):\nModuleNotFoundError: No module named 'utils'"
    },
    {
      "job_id": "20261202T014001Z_f1cf91a677cd_i2710-r3dg-prepush-build-r3",
      "name": "i2710-r3dg-prepush-build-r3",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 126.978,
      "log": "[local path]",
      "log_excerpt": "rootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 113 items\n\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 27%]\n........................................................................ [ 91%]\n.........                                                                [ 99%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [100%]\n\n============================= 113 passed in 20.12s =============================\nPre-push pytest exited 0 in 23.75s"
    }
  ]
}
