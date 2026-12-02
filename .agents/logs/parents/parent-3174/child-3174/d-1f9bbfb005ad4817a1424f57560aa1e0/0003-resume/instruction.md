## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T163850Z_c3da09625c71_worktree-cleanup-3174-prepush",
      "name": "worktree-cleanup-3174-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 539.629,
      "log": "[local path]",
      "log_excerpt": "rootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 116 items\n\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 26%]\n........................................................................ [ 88%]\n.........                                                                [ 96%]\ntests/e2e/development/test_architecture_boundaries.py ....               [100%]\n\n======================== 116 passed in 61.54s (0:01:01) ========================\nPre-push pytest exited 0 in 64.69s"
    }
  ]
}
