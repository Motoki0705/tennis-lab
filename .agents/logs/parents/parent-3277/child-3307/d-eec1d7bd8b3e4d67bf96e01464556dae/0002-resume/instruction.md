## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T003149Z_e84c4ea04f7b_i3307-v6-val",
      "name": "i3307-v6-val",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1560.682,
      "log": "[local path]",
      "log_excerpt": "score video_000/clip_024\nscore video_000/clip_029\nscore video_000/clip_032\nscore video_000/clip_033\nscore video_000/clip_045\nscore video_000/clip_047\nscore video_000/clip_063\n\nreal\t0m18.741s\nuser\t0m7.406s\nsys\t0m1.476s\nIdentical checkout replays: all 11 metric differences and their intervals are exactly zero."
    },
    {
      "job_id": "20261203T003154Z_301015cd6b27_i3307-v5-parity",
      "name": "i3307-v5-parity",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 537.533,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 24576 reserved + 4096 requested > 26741 limit)\nv5 parity video_000/clip_002\nv5 parity video_000/clip_012\nv5 parity video_000/clip_022\nv5 parity video_000/clip_023\nv5 parity video_000/clip_024\nv5 parity video_000/clip_029\nv5 parity video_000/clip_032\nv5 parity video_000/clip_033\nv5 parity video_000/clip_045\nv5 parity video_000/clip_047\nv5 parity video_000/clip_063"
    }
  ]
}
