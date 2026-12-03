## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T162909Z_a5907accfe9f_wide-wiki-en-robots-resume",
      "name": "wide-wiki-en-robots-resume",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 6261.101,
      "log": "[local path]",
      "log_excerpt": "en: checked 2400/3486 ranges\nen: checked 2500/3486 ranges\nen: checked 2600/3486 ranges\nen: checked 2700/3486 ranges\nen: checked 2800/3486 ranges\nen: checked 2900/3486 ranges\nen: checked 3000/3486 ranges\nen: checked 3100/3486 ranges\nen: checked 3200/3486 ranges\nen: checked 3300/3486 ranges\nen: checked 3400/3486 ranges\nen: 2353 articles, 8d629e460ee740c8cb4e71e0e71873ac51336505d44b7721a70279f90ff28183"
    }
  ]
}
