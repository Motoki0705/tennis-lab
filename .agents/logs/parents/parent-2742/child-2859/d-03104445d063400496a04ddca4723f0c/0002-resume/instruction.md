## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T074507Z_cdd06ca52244_placement-sbr-phase1",
      "name": "placement-sbr-phase1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 6829.782,
      "log": "[local path]",
      "log_excerpt": "clip_067 whole_budget_s2 replay 13.3 CPU s\nclip_068 whole_budget_s2 replay 14.9 CPU s\nclip_067 whole_budget_s3 replay 12.7 CPU s\nclip_068 whole_budget_s3 replay 15.0 CPU s\nWrote 414 solver clip rows, 371 change intervals, and 4 validation clips\nRendered jump_clip_008\nRendered jump_clip_064\nRendered turn_clip_065\nRendered turn_clip_001\nRendered swing_clip_050\nRendered swing_clip_000\nRendered missingness_clip_016"
    }
  ]
}
