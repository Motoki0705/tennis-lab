## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T005223Z_4b2330c60335_i2710-w2-build",
      "name": "i2710-w2-build",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 3435.28,
      "log": "[local path]",
      "log_excerpt": "  × Failed to download `open3d==0.18.0`\n  ├─▶ Failed to extract archive:\n  ├─▶ I/O operation failed during extraction\n  ╰─▶ Failed to download distribution due to network timeout. Try increasing"
    },
    {
      "job_id": "20261202T005700Z_3ad8010f6ac9_i2710-w2-2dgs-build-r2",
      "name": "i2710-w2-2dgs-build-r2",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 2475.637,
      "log": "[local path]",
      "log_excerpt": "  × Failed to download `torch @\n  ├─▶ Failed to extract archive:\n  ├─▶ I/O operation failed during extraction\n  ╰─▶ Failed to download distribution due to network timeout. Try increasing"
    },
    {
      "job_id": "20261202T011602Z_a7fc1d78dc26_i2710-mpm-probe-uv",
      "name": "i2710-mpm-probe-uv",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 531.867,
      "log": "[local path]",
      "log_excerpt": "Prepared 1 package in 16.44s\nInstalled 10 packages in 157ms\n + colorama==0.4.6\n + dill==0.4.1\n + markdown-it-py==4.3.0\n + mdurl==0.1.2\n + numpy==1.26.4\n + plyfile==1.1.2\n + pygments==2.21.0\n + rich==15.0.0\n + taichi==1.7.4\n + tqdm==4.67.1"
    },
    {
      "job_id": "20261202T012247Z_2d079aa6dc68_i2710-w2-prepush",
      "name": "i2710-w2-prepush",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 109.874,
      "log": "[local path]",
      "log_excerpt": "skip configuration-source-contracts (no matching change)\nskip documented-preflight (no matching change)\nskip geometry-documentation (no matching change)\nskip github-automation (no matching change)\nskip github-labels (no matching change)\nrun knowledge-reproduction ('knowledge/runs/run-court-weather-sun-letitsnow/2dgs.requirements.txt' matches 'knowledge/runs/**')\n  tests/e2e/skills/test_knowledge_repro_paths.py::test_the_repository_bundles_reference_only_reproducible_scripts\nskip precommit-wrapper (no matching change)\nskip public-documentation (no matching change)\nskip shared-memory-ci-scope (no matching change)\npytest_locked: pytest exceeds the enclosing job's reservation; size the enclosing job with --cpu-slots and --memory-mib (memory_mib: 0 reserved + 3072 requested > 1500 limit)\nPre-push pytest exited 2 in 0.25s"
    }
  ]
}
