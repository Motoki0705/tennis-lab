## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T094441Z_372bce5c4de6_tennis-corpus-review-round1-remaining",
      "name": "tennis-corpus-review-round1-remaining",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1768.064,
      "log": "[local path]",
      "log_excerpt": "batch-01: 12 independently scored cases\nbatch-02: 12 independently scored cases\nbatch-03: 12 independently scored cases\nbatch-04: 12 independently scored cases\nbatch-05: 12 independently scored cases\n/home/kamimura/projects/tennis-lab/data/tennis_domain_corpus/.private/curated-3146-v2-r1/review-round-1/samples.json SHA-256 b1f9f1db332cc4d517459324224fe6ab0118fc2f5abf21e47336711c69b8ee81"
    },
    {
      "job_id": "20261202T095041Z_29139e2a144d_corpus-review-round1-head-prepush",
      "name": "corpus-review-round1-head-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 425.001,
      "log": "[local path]",
      "log_excerpt": "........................................................................ [ 46%]\n....................                                                     [ 55%]\ntests/e2e/development/test_architecture_boundaries.py .................. [ 63%]\n..............................                                           [ 76%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 79%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 89%]\n.....................                                                    [ 99%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 99%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [100%]\n\n======================= 223 passed in 345.72s (0:05:45) ========================\nPre-push pytest exited 0 in 353.33s"
    }
  ]
}
