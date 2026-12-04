## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T043818Z_e73ab5252859_e008-val-combined-placement",
      "name": "e008-val-combined-placement",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 606.232,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise ValueError(f\"Missing or non-regular pinned file: {path}\")\nValueError: Missing or non-regular pinned file: [local path]"
    }
  ]
}
