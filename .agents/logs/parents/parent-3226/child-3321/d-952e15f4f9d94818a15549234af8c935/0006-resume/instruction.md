## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T024416Z_255b159fe9ab_i3321-replay-scene",
      "name": "i3321-replay-scene",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2114.771,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_037 before scene_assembly 0.036s\nvideo_000/clip_037 after player_triangulation 47.996s\nvideo_000/clip_037 after body_placement 10.716s\nvideo_000/clip_037 after scene_assembly 0.019s\nvideo_000/clip_037 passed=True max_m=0.0\nvideo_000/clip_041 before player_triangulation 138.414s\nvideo_000/clip_041 before body_placement 26.146s\nvideo_000/clip_041 before scene_assembly 0.496s\nvideo_000/clip_041 after player_triangulation 127.810s\nvideo_000/clip_041 after body_placement 22.339s\nvideo_000/clip_041 after scene_assembly 0.038s\nvideo_000/clip_041 passed=True max_m=0.0"
    }
  ]
}
