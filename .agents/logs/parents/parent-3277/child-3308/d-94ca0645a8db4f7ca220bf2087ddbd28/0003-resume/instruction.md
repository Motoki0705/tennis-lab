## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T045010Z_26d5aa6b1a90_e008-val-recovery-details",
      "name": "e008-val-recovery-details",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 231.94,
      "log": "[local path]",
      "log_excerpt": "additivity video_000/clip_047\nadditivity video_000/clip_063\nquality video_000/clip_002\nquality video_000/clip_012\nquality video_000/clip_023\nquality video_000/clip_024\nquality video_000/clip_032\nquality video_000/clip_033\nquality video_000/clip_045\nquality video_000/clip_047\nquality video_000/clip_063\n{\"additivity\": {\"e005\": {\"rows\": 68, \"mismatched_rows\": 0}, \"e007\": {\"rows\": 22, \"mismatched_rows\": 0}, \"baseline\": {\"rows\": 36290, \"mismatched_rows\": 0}}, \"disabled_npz_byte_equal_clips\": 11, \"recovered_rows\": 90}"
    }
  ]
}
