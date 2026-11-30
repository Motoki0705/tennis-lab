## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T120627Z_dc7847988b34_i2992-full-chunk-media-v1",
      "name": "i2992-full-chunk-media-v1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 12744.783,
      "log": "[local path]",
      "log_excerpt": "Verified 33 chunks and 116711 frames, inputs 6a4328cdac9619b0692575d703705b1c07086d69c0a431c05332118645f8c62c"
    }
  ]
}
