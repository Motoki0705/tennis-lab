## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T013932Z_996cbc473565_i2710-gsir-wheels-cstdint",
      "name": "i2710-gsir-wheels-cstdint",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 262.532,
      "log": "[local path]",
      "log_excerpt": "ninja: build stopped: subcommand failed.\nTraceback (most recent call last):\n    raise CalledProcessError(retcode, process.args,\nsubprocess.CalledProcessError: Command '['ninja', '-v', '-j', '2']' returned non-zero exit status 1.\nTraceback (most recent call last):\n    raise RuntimeError(message) from e\nRuntimeError: Error compiling objects for extension\n  × Failed to build\n  ├─▶ The build backend returned an error\n  ╰─▶ Call to `setuptools.build_meta:__legacy__.build_wheel` failed (exit"
    },
    {
      "job_id": "20261202T014023Z_8526bb83b19c_i2710-gsir-cstdint-prepush",
      "name": "i2710-gsir-cstdint-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 81.224,
      "log": "[local path]",
      "log_excerpt": "rootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 113 items\n\ntests/e2e/agents_ops/test_agents_docs.py ............................... [ 27%]\n........................................................................ [ 91%]\n.........                                                                [ 99%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [100%]\n\n============================= 113 passed in 20.15s =============================\nPre-push pytest exited 0 in 24.69s"
    }
  ]
}
