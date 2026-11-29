## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T043643Z_d23973b21b51_i2743-refinement-smoke",
      "name": "i2743-refinement-smoke",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 116.496,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_033 {'verified_input': 7.157851644005859, 'model': 3.770741332002217, 'comparison': 82.96149262200925}\nCompared 1 clips on CPU in 96.01 s\nwall_s=116.47 peak_rss_kib=1325836"
    }
  ]
}
