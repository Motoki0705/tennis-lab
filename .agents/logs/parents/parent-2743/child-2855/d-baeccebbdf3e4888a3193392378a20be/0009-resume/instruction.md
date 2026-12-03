## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T081540Z_e832bd88a5f9_i2855-frozen-test",
      "name": "i2855-frozen-test",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 815.145,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_019 {'verified_input': 4.05869680797332, 'model': 8.917006198316813e-06, 'comparison': 41.46987703000195}\nvideo_000/clip_027 {'verified_input': 2.4924086630053353, 'model': 7.694005034863949e-06, 'comparison': 23.1746971970133}\nvideo_000/clip_028 {'verified_input': 10.909494961990276, 'model': 1.0629999451339245e-05, 'comparison': 109.79159563299618}\nvideo_000/clip_037 {'verified_input': 2.4040384980035014, 'model': 5.551002686843276e-06, 'comparison': 25.49158111200086}\nvideo_000/clip_040 {'verified_input': 3.824591231998056, 'model': 9.538023732602596e-06, 'comparison': 36.1978405979753}\nvideo_000/clip_043 {'verified_input': 6.45625107397791, 'model': 1.201301347464323e-05, 'comparison': 61.6072470509971}\nvideo_000/clip_048 {'verified_input': 10.305498267000075, 'model': 9.728013537824154e-06, 'comparison': 76.39771717900294}\nvideo_000/clip_053 {'verified_input': 4.6231471369974315, 'model': 7.274007657542825e-06, 'comparison': 48.55531479199999}\nvideo_000/clip_056 {'verified_input': 6.459549699007766, 'model': 6.071000825613737e-06, 'comparison': 75.15239676300553}\nvideo_000/clip_064 {'verified_input': 14.756399581994629, 'model': 8.695991709828377e-06, 'comparison': 107.57957177198841}\nCompared 11 clips on CPU in 731.95 s\nFixed test completed in 808.12 s"
    }
  ]
}
