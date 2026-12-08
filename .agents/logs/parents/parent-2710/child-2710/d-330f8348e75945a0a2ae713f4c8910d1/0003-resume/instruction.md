## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T013310Z_fae2860f44c6_i2710-r3dg-cu130-build-r2",
      "name": "i2710-r3dg-cu130-build-r2",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 170.1,
      "log": "[local path]",
      "log_excerpt": "[local path]"uint32_t\" is undefined\n8 errors detected in the compilation of \"[local path]".\nninja: build stopped: subcommand failed.\nTraceback (most recent call last):\n    raise CalledProcessError(retcode, process.args,\nsubprocess.CalledProcessError: Command '['ninja', '-v', '-j', '2']' returned non-zero exit status 1.\nTraceback (most recent call last):\n    raise RuntimeError(message) from e\nRuntimeError: Error compiling objects for extension\n  × Failed to build\n  ├─▶ The build backend returned an error\n  ╰─▶ Call to `setuptools.build_meta:__legacy__.build_wheel` failed (exit"
    },
    {
      "job_id": "20261202T013333Z_db719bed6b5c_i2710-r3dg-prepush-build-r2",
      "name": "i2710-r3dg-prepush-build-r2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 307.05,
      "log": "[local path]",
      "log_excerpt": "rootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 113 items\n\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 27%]\n........................................................................ [ 91%]\n.........                                                                [ 99%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [100%]\n\n============================= 113 passed in 19.90s =============================\nPre-push pytest exited 0 in 23.36s"
    }
  ]
}
