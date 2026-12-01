## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T122156Z_3e16327d7d69_i2961-record-main-original-selection",
      "name": "i2961-record-main-original-selection",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3304.02,
      "log": "[local path]",
      "log_excerpt": "wasb video_000/clip_040 160 417\ncurrent video_000/clip_043 229 709\nwasb video_000/clip_043 229 709\ncurrent video_000/clip_048 314 873\nwasb video_000/clip_048 314 873\ncurrent video_000/clip_053 183 546\nwasb video_000/clip_053 183 546\ncurrent video_000/clip_056 194 763\nwasb video_000/clip_056 194 763\ncurrent video_000/clip_064 488 1252\nwasb video_000/clip_064 488 1252\n{'clips': {'video_000/clip_004': True, 'video_000/clip_019': True, 'video_000/clip_027': True, 'video_000/clip_028': True, 'video_000/clip_037': True, 'video_000/clip_040': True, 'video_000/clip_043': True, 'video_000/clip_048': True, 'video_000/clip_053': True, 'video_000/clip_056': True, 'video_000/clip_064': True}, 'pilot': {'video_000/clip_004': True}, 'wall_seconds': 567.3197826159885}"
    },
    {
      "job_id": "20261130T122156Z_55bd9f828328_i2961-record-main-heldout-selection",
      "name": "i2961-record-main-heldout-selection",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 695.26,
      "log": "[local path]",
      "log_excerpt": "wasb video_000/clip_040 160 417\ncurrent video_000/clip_043 229 709\nwasb video_000/clip_043 229 709\ncurrent video_000/clip_048 314 873\nwasb video_000/clip_048 314 873\ncurrent video_000/clip_053 183 546\nwasb video_000/clip_053 183 546\ncurrent video_000/clip_056 194 763\nwasb video_000/clip_056 194 763\ncurrent video_000/clip_064 488 1252\nwasb video_000/clip_064 488 1252\n{'clips': {'video_000/clip_004': True, 'video_000/clip_019': True, 'video_000/clip_027': True, 'video_000/clip_028': True, 'video_000/clip_037': True, 'video_000/clip_040': True, 'video_000/clip_043': True, 'video_000/clip_048': True, 'video_000/clip_053': True, 'video_000/clip_056': True, 'video_000/clip_064': True}, 'pilot': {'video_000/clip_004': True}, 'wall_seconds': 666.758211634995}"
    }
  ]
}
