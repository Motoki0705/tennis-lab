## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T002838Z_19a8beefb352_i3300-b-cache-variants",
      "name": "i3300-b-cache-variants",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 768.387,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 2 requested > 10 limit, memory_mib: 24576 reserved + 4096 requested > 26741 limit)\nRead C1 configuration and bind archived assets without CUDA\nBound video_000/clip_007\nBound video_000/clip_022\nBound video_000/clip_027\nBound video_000/clip_030\nBound video_000/clip_035\nBound video_000/clip_037\nBound video_000/clip_041\n41']], 'observation_cache': [['video_000/clip_007', 'video_000/clip_022', 'video_000/clip_027', 'video_000/clip_030'], ['video_000/clip_035', 'video_000/clip_037', 'video_000/clip_041']], 'observation_cache_and_first_association': [['video_000/clip_007'], ['video_000/clip_022'], ['video_000/clip_027'], ['video_000/clip_030'], ['video_000/clip_035'], ['video_000/clip_037'], ['video_000/clip_041']]}"
    }
  ]
}
