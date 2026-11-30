## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T051923Z_ca408c71651c_i2961-wasb-windows-and-court",
      "name": "i2961-wasb-windows-and-court",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1681.825,
      "log": "[local path]",
      "log_excerpt": "Completed video_000/chunk_0150000 (1/5)\nCompleted video_000/chunk_0210000 (2/5)\nCompleted video_000/chunk_0270000 (3/5)\nCompleted video_000/chunk_0330000 (4/5)\nCompleted video_000/chunk_0390000 (5/5)\ntrue"
    }
  ]
}
