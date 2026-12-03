## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T030923Z_f43c787979dd_e002-validation",
      "name": "e002-validation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1023.497,
      "log": "[local path]",
      "log_excerpt": "verify baseline video_000/clip_063\nscore video_000/clip_002\nscore video_000/clip_012\nscore video_000/clip_022\nscore video_000/clip_023\nscore video_000/clip_024\nscore video_000/clip_029\nscore video_000/clip_032\nscore video_000/clip_033\nscore video_000/clip_045\nscore video_000/clip_047\nscore video_000/clip_063"
    }
  ]
}
