## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T024726Z_ab6284e2075d_i3308-e001-v6-val",
      "name": "i3308-e001-v6-val",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 150.388,
      "log": "[local path]",
      "log_excerpt": "  place video_000/clip_033 P5\n  8 missing, 0 severe; 10.900s\nvideo_000/clip_045\n  8 missing, 0 severe; 1.645s\nvideo_000/clip_047\n  place video_000/clip_047 P1\n  5 missing, 1 severe; 12.979s\nvideo_000/clip_063\n  place video_000/clip_063 P3\n  3 missing, 0 severe; 8.316s\nTotal 142.148s\nReport written to outputs/e001/run/report.md"
    }
  ]
}
