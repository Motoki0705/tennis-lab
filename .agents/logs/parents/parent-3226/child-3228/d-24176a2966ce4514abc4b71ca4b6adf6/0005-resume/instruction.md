## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T031109Z_6b66ea0cdc9d_i3228-cpu-nodes",
      "name": "i3228-cpu-nodes",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3410.531,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_041 scene_assembly 0.329s\nvideo_000/clip_041 event_detection 0.011s\nmultiview begins at 2026-12-02T12:57:52+09:00\nvideo_000/clip_007: 12.610s S1\nvideo_000/clip_022: 37.524s S1\nvideo_000/clip_027: 9.545s S1\nvideo_000/clip_030: 19.455s S1\nvideo_000/clip_035: 63.069s S1\nvideo_000/clip_037: 8.857s S1\nvideo_000/clip_041: 25.989s S1\nidentity begins at 2026-12-02T13:06:16+09:00\nID linking: 69 clips"
    }
  ]
}
