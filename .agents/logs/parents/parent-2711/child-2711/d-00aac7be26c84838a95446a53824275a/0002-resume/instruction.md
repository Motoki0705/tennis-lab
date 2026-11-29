## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T035340Z_5b219a3565d4_spin2711-dev",
      "name": "spin2711-dev",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1135.837,
      "log": "[local path]",
      "log_excerpt": "ERROR  CUDA toolkit: CUDA toolkit 12.8 at [local path] and Torch CUDA 13.2 differ in major version. Set --cuda-home DIR to a matching toolkit.\nERROR  Third-party assets: detector → [local path] missing user-acquired file. Official source: https://drive.google.com/drive/folders/1qD5m1NmK0kjE5hh-G17XUX751WsEG-h_\nERROR  Preflight: exit 1"
    },
    {
      "job_id": "20261129T035341Z_dedda89d9bce_spin2711-scene",
      "name": "spin2711-scene",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 1817.016,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise JSONDecodeError(\"Expecting value\", s, err.value) from None\njson.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)"
    }
  ]
}
