## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T173703Z_05d29dde9da3_i2992-train-val-v1",
      "name": "i2992-train-val-v1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1260.417,
      "log": "[local path]",
      "log_excerpt": "baseline: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nscore-035: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nscore-020: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\ngate-off: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\npair-30: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nreproj-30: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nreproj-40: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nlinear-3: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nlinear-6: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nrefiner-coordinates: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nrefiner-gap-3: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nSelected None after train/val, 1143.65 CPU wall seconds"
    }
  ]
}
