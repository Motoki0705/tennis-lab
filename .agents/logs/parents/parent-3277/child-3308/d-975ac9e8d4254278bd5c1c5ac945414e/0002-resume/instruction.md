## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T031532Z_d4c840b37d2b_e004-val-body-placement",
      "name": "e004-val-body-placement",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1382.831,
      "log": "[local path]",
      "log_excerpt": "aluation/knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json --body-models [local path] --e001 [local path] --output-dir [local path] \ndiagnostics video_000/clip_002\ndiagnostics video_000/clip_012\ndiagnostics video_000/clip_022\ndiagnostics video_000/clip_023\ndiagnostics video_000/clip_024\ndiagnostics video_000/clip_029\ndiagnostics video_000/clip_032\ndiagnostics video_000/clip_033\ndiagnostics video_000/clip_045\ndiagnostics video_000/clip_047\ndiagnostics video_000/clip_063"
    }
  ]
}
