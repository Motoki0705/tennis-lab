## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T182345Z_285e7becd5bb_wide-review-comparison",
      "name": "wide-review-comparison",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3430.818,
      "log": "[local path]",
      "log_excerpt": "review checked 4/23 packets\nreview checked 8/23 packets\nreview checked 12/23 packets\nreview checked 16/23 packets\nreview checked 20/23 packets\nreview checked 23/23 packets\nreview result SHA-256 89d5a9d15d464cb59409b8b173b26d66a597498a1986aa43f1e462760b27ffdc"
    }
  ]
}
