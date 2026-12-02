## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T042150Z_bfcca1541aab_i3228-host-profile",
      "name": "i3228-host-profile",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 923.473,
      "log": "[local path]",
      "log_excerpt": "    self._write_record(kind, error)\n    stats = dispatches.setdefault(attrs[\"model\"], {\"batches\": 0, \"failed\": 0, \"items\": 0,\nKeyError: 'model'\npy-spy> Wrote raw flamegraph data to '[local path]'. Samples: 11620 Errors: 4\npy-spy> Wrote raw flamegraph data to '[local path]'. Samples: 2942 Errors: 1\nTraceback (most recent call last):\n    self._finish(kind, error)\n    self._write_record(kind, error)\n    stats = dispatches.setdefault(attrs[\"model\"], {\"batches\": 0, \"failed\": 0, \"items\": 0,\nKeyError: 'model'\npy-spy> Wrote raw flamegraph data to '[local path]'. Samples: 6914 Errors: 0\npy-spy> Wrote raw flamegraph data to '[local path]'. Samples: 1178 Errors: 0"
    },
    {
      "job_id": "20261202T042156Z_0567d17ccaec_i3228-cpu-scale",
      "name": "i3228-cpu-scale",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 36810.926,
      "log": "[local path]",
      "log_excerpt": "player_triangulation thread 1: 33.130s\nplayer_triangulation thread 2: 92.052s\nplayer_triangulation thread 4: 174.277s\nplayer_triangulation thread 8: 154.115s\nplayer_triangulation process 1: 42.311s\nplayer_triangulation process 2: 24.344s\nplayer_triangulation process 4: 15.805s\nplayer_triangulation process 8: 13.464s\nbody_placement process 1: 114.408s\nbody_placement process 2: 55.613s\nbody_placement process 4: 39.641s\nbody_placement process 8: 35.792s"
    }
  ]
}
