## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T074921Z_508f46443679_i2855-val-baseline",
      "name": "i2855-val-baseline",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1679.069,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_002 {'verified_input': 17.81083332801063, 'model': 4.061773523004376, 'comparison': 431.0077296019881}\nvideo_000/clip_012 {'verified_input': 20.026392530999146, 'model': 9.889001375995576e-06, 'comparison': 225.59465243300656}\nvideo_000/clip_022 {'verified_input': 13.196678267995594, 'model': 1.1431999155320227e-05, 'comparison': 144.31751815299504}\nvideo_000/clip_023 {'verified_input': 17.802334852007334, 'model': 1.1141004506498575e-05, 'comparison': 197.09940245100006}\nvideo_000/clip_024 {'verified_input': 2.8850528600014513, 'model': 1.1131007340736687e-05, 'comparison': 44.77199641500192}\nvideo_000/clip_029 {'verified_input': 11.052271439999458, 'model': 1.1701995390467346e-05, 'comparison': 142.91141531500034}\nvideo_000/clip_032 {'verified_input': 5.662034317996586, 'model': 1.09999964479357e-05, 'comparison': 79.45400280799367}\nvideo_000/clip_033 {'verified_input': 5.300548864994198, 'model': 1.1431999155320227e-05, 'comparison': 61.48867376999988}\nvideo_000/clip_045 {'verified_input': 3.813067612994928, 'model': 1.0939998901449144e-05, 'comparison': 49.46393500099657}\nvideo_000/clip_047 {'verified_input': 8.938766182996915, 'model': 8.054994395934045e-06, 'comparison': 114.20673189900117}\nvideo_000/clip_063 {'verified_input': 3.4469977480039233, 'model': 8.836999768391252e-06, 'comparison': 50.11510788000305}\nCompared 11 clips on CPU in 1662.02 s"
    }
  ]
}
