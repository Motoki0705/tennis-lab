## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T012836Z_9e1b9e10e971_meiji-v6-review-audit",
      "name": "meiji-v6-review-audit",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 26.833,
      "log": "[local path]",
      "log_excerpt": "\nreal\t0m26.711s\nuser\t0m25.792s\nsys\t0m5.569s\n{\"gt_id\": {\"attempt\": 0, \"point\": 0}, \"match_default\": {\"attempt\": 0, \"point\": 0}}\nf624c730f559099b712fc5a06e25df08b5bf3834f4a2ba44a57d927b771f102c  outputs/3282-review-a71ed2d8c/gt-id.json\n1f2f92dcf814bd502f10b1f1673e48fd9d2d9e282fe02bfb2160837af66ceff4  outputs/3282-review-a71ed2d8c/match-default.json\na1be905397ae5a2ab7ca3cf372130dfc3fee0933f190db26e3f73bc7ff0f4018  outputs/3282-review-a71ed2d8c/metrics.json"
    }
  ]
}

## 親からの補足

前回の自動再開は、ワーカーが起動する前に runtime に拒否されました（rejected_before_start）。上の job の結果を確認して、作業を続けてください。報告の条件は前回の指示（major 1〜3 の修正、確定から保留に変わった件数と理由の内訳、監査 JSON・README・再現ハッシュの更新、push 前の規約テスト、PR 本文の追記、完全な HEAD）のとおりです。
