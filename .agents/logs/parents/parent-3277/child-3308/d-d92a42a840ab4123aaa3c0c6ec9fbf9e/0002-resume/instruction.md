## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T031155Z_8dcf4d58e24e_e003-candidate-score",
      "name": "e003-candidate-score",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 361.319,
      "log": "[local path]",
      "log_excerpt": "score video_000/clip_002\nscore video_000/clip_012\nscore video_000/clip_022\nscore video_000/clip_023\nscore video_000/clip_024\nscore video_000/clip_029\nscore video_000/clip_032\nscore video_000/clip_033\nscore video_000/clip_045\nscore video_000/clip_047\nscore video_000/clip_063\nha256sum ./outputs/e003/validation-qIHTIZyt/overrides.json ./outputs/e003/validation-qIHTIZyt/candidate/receipt.json ./outputs/e003/validation-qIHTIZyt/report.json"
    },
    {
      "job_id": "20261203T031337Z_7a04854b93e8_e003-disabled-and-refits",
      "name": "e003-disabled-and-refits",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1061.697,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise ValueError(f\"Missing or non-regular pinned file: {path}\")\nValueError: Missing or non-regular pinned file: [local path]"
    }
  ]
}
