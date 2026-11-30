## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T074540Z_88aa60af241b_issue-2983-major-board",
      "name": "issue-2983-major-board",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 107.374,
      "log": "[local path]",
      "log_excerpt": "platform linux -- Python 3.11.15, pytest-9.1.1, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncreated: 8/8 workers\n8 workers [235 items]\n\n........................................................................ [ 30%]\n........................................................................ [ 61%]\n........................................................................ [ 91%]\n...................                                                      [100%]\n======================= 235 passed in 103.06s (0:01:43) ========================"
    }
  ]
}
