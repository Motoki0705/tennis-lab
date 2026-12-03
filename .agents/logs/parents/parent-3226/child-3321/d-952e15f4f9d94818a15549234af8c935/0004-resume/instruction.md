## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T015836Z_497d0f41e3a9_i3321-replay-tracking-selection",
      "name": "i3321-replay-tracking-selection",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 701.013,
      "log": "[local path]",
      "log_excerpt": "person_tracking/cam1: 781/781 frames\nvideo_000/clip_041/cam1 tracking=True selection=True\nperson_tracking/cam2: 0/781 frames\nperson_tracking/cam2: 781/781 frames\nperson_tracking/cam2: 0/781 frames\nperson_tracking/cam2: 781/781 frames\nvideo_000/clip_041/cam2 tracking=True selection=True\nperson_tracking/cam3: 0/781 frames\nperson_tracking/cam3: 781/781 frames\nperson_tracking/cam3: 0/781 frames\nperson_tracking/cam3: 781/781 frames\nvideo_000/clip_041/cam3 tracking=True selection=True"
    },
    {
      "job_id": "20261203T015537Z_948311decf66_i3321-prepush",
      "name": "i3321-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 253.658,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 99 items\n\ntests/e2e/development/test_architecture_boundaries.py .................. [ 18%]\n..............................                                           [ 48%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 54%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 77%]\n.....................                                                    [ 98%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [100%]\n\n======================== 99 passed in 248.67s (0:04:08) ========================\nPre-push pytest exited 0 in 253.48s"
    }
  ]
}
