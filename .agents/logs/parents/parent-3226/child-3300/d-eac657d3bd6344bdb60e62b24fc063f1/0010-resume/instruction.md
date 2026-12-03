## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T023549Z_352a740c2247_i3300-production-declarations-v3",
      "name": "i3300-production-declarations-v3",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 170.68,
      "log": "[local path]",
      "log_excerpt": "Serialized worker requests for video_000/clip_007\nSerialized worker requests for video_000/clip_022\nSerialized worker requests for video_000/clip_027\nSerialized worker requests for video_000/clip_030\nSerialized worker requests for video_000/clip_035\nSerialized worker requests for video_000/clip_037\nSerialized worker requests for video_000/clip_041\n{'standard': {'count': 98, 'largest': {'key': ('video_000/clip_007', 'court_detection/cam0'), 'type': 'SharedCourtModule', 'request_bytes': 6024892}}, 'multiview': {'count': 14, 'largest': {'key': ('video_000/clip_035', 'scene_assembly'), 'type': 'TrackedScene', 'request_bytes': 23766}}}"
    },
    {
      "job_id": "20261203T023549Z_88a527e4bf01_i3300-prepush-cpu-workers",
      "name": "i3300-prepush-cpu-workers",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 281.17,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 59%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 286 passed in 275.04s (0:04:35) ========================\nPre-push pytest exited 0 in 280.93s"
    }
  ]
}
