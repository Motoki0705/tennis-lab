## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T012636Z_ed5cea70c579_i2710-w1-wheel",
      "name": "i2710-w1-wheel",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 365.244,
      "log": "[local path]",
      "log_excerpt": "[local path]"uint32_t\" is undefined\n8 errors detected in the compilation of \"[local path]".\nninja: build stopped: subcommand failed.\nTraceback (most recent call last):\n    raise CalledProcessError(retcode, process.args,\nsubprocess.CalledProcessError: Command '['ninja', '-v', '-j', '2']' returned non-zero exit status 2.\nTraceback (most recent call last):\n    raise RuntimeError(message) from e\nRuntimeError: Error compiling objects for extension\n  × Failed to build\n  ├─▶ The build backend returned an error\n  ╰─▶ Call to `setuptools.build_meta:__legacy__.build_wheel` failed (exit"
    }
  ]
}
