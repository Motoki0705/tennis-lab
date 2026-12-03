## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T034909Z_8e12c33c9689_e005-validation",
      "name": "e005-validation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 668.385,
      "log": "[local path]",
      "log_excerpt": "replay video_000/clip_022\nreplay video_000/clip_023\nreplay video_000/clip_024\nreplay video_000/clip_029\nreplay video_000/clip_032\nreplay video_000/clip_033\nreplay video_000/clip_045\nreplay video_000/clip_047\nreplay video_000/clip_063\ndisabled: all 11 clips agree exactly (11/11 identical NPZ SHA-256)\n8e5502a7cadd98df03fb7274292b8ce099f4d858 [local path] [local path]"
    }
  ]
}
