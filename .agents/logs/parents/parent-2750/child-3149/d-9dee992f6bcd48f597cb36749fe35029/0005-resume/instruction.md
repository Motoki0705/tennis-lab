## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T110258Z_b5a4f84ca950_corpus-review-v2-old-release",
      "name": "corpus-review-v2-old-release",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2743.404,
      "log": "[local path]",
      "log_excerpt": "pilot: 12 independently scored cases\n/home/kamimura/projects/tennis-lab/data/tennis_domain_corpus/.private/curated-3146-v2-r1/review-rubric-v2-baseline/samples.json SHA-256 b1f9f1db332cc4d517459324224fe6ab0118fc2f5abf21e47336711c69b8ee81\nbatch-01: 12 independently scored cases\nbatch-02: 12 independently scored cases\nbatch-03: 12 independently scored cases\nbatch-04: 12 independently scored cases\nbatch-05: 12 independently scored cases\n/home/kamimura/projects/tennis-lab/data/tennis_domain_corpus/.private/curated-3146-v2-r1/review-rubric-v2-baseline/samples.json SHA-256 b1f9f1db332cc4d517459324224fe6ab0118fc2f5abf21e47336711c69b8ee81\n/home/kamimura/projects/tennis-lab/data/tennis_domain_corpus/.private/curated-3146-v2-r1/review-rubric-v2-baseline/ballots-v2-baseline.json SHA-256 67934173cd3edc90b94c036d003fcc79463d26e23ae48fba82fa949a3426d6d6"
    }
  ]
}
