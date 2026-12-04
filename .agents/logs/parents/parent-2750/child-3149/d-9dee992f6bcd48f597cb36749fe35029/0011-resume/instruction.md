## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T010420Z_11507196f6fc_corpus-review-round3-judge",
      "name": "corpus-review-round3-judge",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3511.401,
      "log": "[local path]",
      "log_excerpt": "batch-01: 12 independently scored cases\nbatch-02: 12 independently scored cases\nbatch-03: 12 independently scored cases\nbatch-04: 12 independently scored cases\nbatch-05: 12 independently scored cases\nbatch-06: 12 independently scored cases\nbatch-07: 12 independently scored cases\nbatch-08: 12 independently scored cases\nbatch-09: 7 independently scored cases\noutputs/domain-corpus-review/curated-3149-r2/review-round-3/samples.json SHA-256 923e374dc200b4e3709e984d82af3d517812c7a5dc620df3a5e920bec5d4aa92\nAll planned independent judge pairs returned.\noutputs/domain-corpus-review/curated-3149-r2/review-round-3/ballots-round3.json SHA-256 83e6d0c3229673b655b1a58762a1f63fc17ab959d35d5e421c950d869536005a"
    }
  ]
}
