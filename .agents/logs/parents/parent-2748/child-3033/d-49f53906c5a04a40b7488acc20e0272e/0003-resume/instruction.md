## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T234647Z_515c484a280a_i3033-auto-ball-degradation-v2",
      "name": "i3033-auto-ball-degradation-v2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 44.115,
      "log": "[local path]",
      "log_excerpt": "Verified C7/C9/C10 evidence and loaded 58 clips in 2.07 s\nReplayed 6728 clip/condition pairs\nVerified controls for all splits, elapsed 41.59 s\nVerified and exported 348 condition/split rows and 3132 coverage rows"
    }
  ]
}
