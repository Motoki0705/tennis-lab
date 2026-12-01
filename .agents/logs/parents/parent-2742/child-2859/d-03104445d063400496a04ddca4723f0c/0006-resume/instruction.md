## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T111817Z_603939a49da3_placement-sbr-fixed-test",
      "name": "placement-sbr-fixed-test",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 598.744,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    \"failed_intervals_end_frame_exclusive\": [\nKeyError: 'nfev'"
    },
    {
      "job_id": "20261130T111817Z_844008ced102_placement-sbr-recovery-review",
      "name": "placement-sbr-recovery-review",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 86.188,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise ValueError(\nValueError: The recovery replay changed from phase 1 in clip_016 S0"
    }
  ]
}
