## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T055423Z_b1bef73ca697_i2710-r3dg-bvh-publication-build",
      "name": "i2710-r3dg-bvh-publication-build",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 191.701,
      "log": "[local path]",
      "log_excerpt": "warning: Failed to hardlink files; falling back to full copy. This may lead to degraded performance."
    },
    {
      "job_id": "20261202T055609Z_1eba9c088ee4_i2710-r3dg-benchmark-prepush",
      "name": "i2710-r3dg-benchmark-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 27.049,
      "log": "[local path]",
      "log_excerpt": "rootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 113 items\n\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 27%]\n........................................................................ [ 91%]\n.........                                                                [ 99%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [100%]\n\n============================= 113 passed in 13.29s =============================\nPre-push pytest exited 0 in 16.32s"
    }
  ]
}
