## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T220709Z_2822f92810fb_i3029-train-val-v1",
      "name": "i3029-train-val-v1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 663.38,
      "log": "[local path]",
      "log_excerpt": "Verified video_000/chunk_1799666: 29/31 chunks\nVerified video_000/chunk_1859666: 30/31 chunks\nVerified video_000/chunk_1919666: 31/31 chunks\nannotation_ball Auto: {'references': 106, 'decided': 57, 'correct': 53, 'false_confirmed': 1, 'unverifiable': 3, 'false_confirmed_rate': 0.018518518518518517}\nbaseline Auto: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nscore-020 Auto: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\npair-020 Auto: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\npair-035 Auto: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\ntriple-020 Auto: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\npair-020-temporal Auto: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\npair-010-temporal Auto: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nTrain/val selection: None. CPU wall time: 656.77 s"
    }
  ]
}
