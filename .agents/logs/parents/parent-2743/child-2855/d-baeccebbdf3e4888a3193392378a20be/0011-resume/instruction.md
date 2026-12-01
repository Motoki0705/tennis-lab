## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T084949Z_0a53aa10a96b_i2855-analyze-saved-test-gate-parity",
      "name": "i2855-analyze-saved-test-gate-parity",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 229.296,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_019: 1956 common heading frames, 3 turns, 16.6 s\nvideo_000/clip_027: 829 common heading frames, 0 turns, 7.1 s\nvideo_000/clip_028: 4442 common heading frames, 10 turns, 35.6 s\nvideo_000/clip_037: 1073 common heading frames, 4 turns, 8.2 s\nvideo_000/clip_040: 1452 common heading frames, 3 turns, 12.5 s\nvideo_000/clip_043: 2108 common heading frames, 0 turns, 19.6 s\nvideo_000/clip_048: 2508 common heading frames, 0 turns, 25.9 s\nvideo_000/clip_053: 1745 common heading frames, 2 turns, 15.3 s\nvideo_000/clip_056: 2434 common heading frames, 4 turns, 18.9 s\nvideo_000/clip_064: 3538 common heading frames, 5 turns, 27.7 s\nScored the saved artifacts from 11 clips in 203.07 s\nTest rules applied to 11 clips; E5 C pass=True; 8.91 s"
    }
  ]
}
