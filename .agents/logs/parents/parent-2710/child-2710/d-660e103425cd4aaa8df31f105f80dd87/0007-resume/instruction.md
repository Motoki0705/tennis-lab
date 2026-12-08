## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T014512Z_00b92fa8880f_i2710-gsir-wheels-utils",
      "name": "i2710-gsir-wheels-utils",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 389.845,
      "log": "[local path]",
      "log_excerpt": "[local path]"
    },
    {
      "job_id": "20261202T014547Z_b9c5f8618f16_i2710-gsir-utils-prepush",
      "name": "i2710-gsir-utils-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 254.679,
      "log": "[local path]",
      "log_excerpt": "rootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 113 items\n\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 27%]\n........................................................................ [ 91%]\n.........                                                                [ 99%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [100%]\n\n============================= 113 passed in 19.66s =============================\nPre-push pytest exited 0 in 23.13s"
    }
  ]
}
