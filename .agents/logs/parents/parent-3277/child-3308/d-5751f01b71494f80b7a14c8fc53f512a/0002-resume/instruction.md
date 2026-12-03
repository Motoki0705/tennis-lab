## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T040233Z_e50d84fa0ddb_e007-val-gvhmr-fixed-endpoint",
      "name": "e007-val-gvhmr-fixed-endpoint",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 817.966,
      "log": "[local path]",
      "log_excerpt": "worktree-outputs/parent-3277-issue-3308-e004/e004/validation-fc8411715 --boundary-audit [local path] --output [local path] --commit b135af55ba987700f4a0c2122f86a2aee1fa0134 \ndiagnostics video_000/clip_002\ndiagnostics video_000/clip_012\ndiagnostics video_000/clip_022\ndiagnostics video_000/clip_023\ndiagnostics video_000/clip_024\ndiagnostics video_000/clip_029\ndiagnostics video_000/clip_032\ndiagnostics video_000/clip_033\ndiagnostics video_000/clip_045\ndiagnostics video_000/clip_047\ndiagnostics video_000/clip_063"
    }
  ]
}
