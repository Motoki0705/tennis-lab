## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T001220Z_8bcd834f3e21_i3302-jacobian-replay-v3",
      "name": "i3302-jacobian-replay-v3",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2305.174,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_037 finite_difference triangulation 59.570s\nvideo_000/clip_037 analytic standard S1 14.141s\nvideo_000/clip_037 finite_difference standard S1 15.444s\nvideo_000/clip_037 analytic multiview S1 11.227s\nvideo_000/clip_037 finite_difference multiview S1 11.320s\nvideo_000/clip_041 finite_difference triangulation 126.585s\nvideo_000/clip_041 analytic triangulation 111.044s\nvideo_000/clip_041 finite_difference standard S1 26.357s\nvideo_000/clip_041 analytic standard S1 26.325s\nvideo_000/clip_041 finite_difference multiview S1 26.095s\nvideo_000/clip_041 analytic multiview S1 26.089s\nCompleted 7 paired clips; results at [local path]"
    }
  ]
}
