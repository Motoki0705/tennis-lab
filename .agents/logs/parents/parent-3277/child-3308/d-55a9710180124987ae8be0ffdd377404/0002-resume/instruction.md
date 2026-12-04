## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T035116Z_83bc506da279_e006-validation",
      "name": "e006-validation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1964.995,
      "log": "[local path]",
      "log_excerpt": "[S4 replay] cwd=[local path] --body-models [local path] --placement-overrides [local path] --output [local path] \n[S4 score] cwd=[local path] --candidate [local path] --output [local path] \n[S5 replay] cwd=[local path] --body-models [local path] --placement-overrides [local path] --output [local path] \n[S5 score] cwd=[local path] --candidate [local path] --output [local path] \n[S6 replay] cwd=[local path] --body-models [local path] --placement-overrides [local path] --output [local path] \n[S6 score] cwd=[local path] --candidate [local path] --output [local path] "
    },
    {
      "job_id": "20261203T035133Z_bd945821e2aa_e006-diagnosis",
      "name": "e006-diagnosis",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 664.744,
      "log": "[local path]",
      "log_excerpt": "tion/knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json --body-models [local path] --reuse [local path] --output [local path] \nvideo_000/clip_002: 4491 scored, 7 severe\nvideo_000/clip_012: 2601 scored, 3 severe\nvideo_000/clip_022: 3453 scored, 7 severe\nvideo_000/clip_023: 5989 scored, 4 severe\nvideo_000/clip_024: 1302 scored, 0 severe\nvideo_000/clip_029: 3223 scored, 0 severe\nvideo_000/clip_032: 1479 scored, 0 severe\nvideo_000/clip_033: 1341 scored, 0 severe\nvideo_000/clip_045: 1088 scored, 0 severe\nvideo_000/clip_047: 2862 scored, 1 severe\nvideo_000/clip_063: 1077 scored, 0 severe"
    }
  ]
}
