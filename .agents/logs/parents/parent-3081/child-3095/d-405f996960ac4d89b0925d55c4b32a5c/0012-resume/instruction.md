## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T151944Z_e9f66bd8e519_e2e-3095-integrated-skill-prepush",
      "name": "e2e-3095-integrated-skill-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 61.051,
      "log": "[local path]",
      "log_excerpt": "rootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.4.0rc3, anyio-4.13.0, xdist-3.8.0\ncollected 120 items\n\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 25%]\n........................................................................ [ 85%]\n.............                                                            [ 96%]\ntests/e2e/development/test_architecture_boundaries.py ....               [100%]\n\n============================= 120 passed in 58.22s =============================\nPre-push pytest exited 0 in 60.88s"
    },
    {
      "job_id": "20261202T152021Z_6e8ea186b94d_e2e-3095-shared-court-publication",
      "name": "e2e-3095-shared-court-publication",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 217.856,
      "log": "[local path]",
      "log_excerpt": "skip configuration-audit (no matching change)\nskip configuration-source-contracts (no matching change)\nskip documented-preflight (no matching change)\nskip geometry-documentation (no matching change)\nskip github-automation (no matching change)\nskip github-labels (no matching change)\nskip knowledge-reproduction (no matching change)\nskip precommit-wrapper (no matching change)\nskip public-documentation (no matching change)\nskip shared-memory-ci-scope (no matching change)\npytest_locked: pytest exceeds the enclosing job's reservation; size the enclosing job with --cpu-slots and --memory-mib (memory_mib: 0 reserved + 3072 requested > 2048 limit)\nPre-push pytest exited 2 in 0.20s"
    }
  ]
}
