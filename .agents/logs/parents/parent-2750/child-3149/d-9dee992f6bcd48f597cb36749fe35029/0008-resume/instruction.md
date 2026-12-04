## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T204011Z_2be7751c0247_corpus-review-round2-judge",
      "name": "corpus-review-round2-judge",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2857.294,
      "log": "[local path]",
      "log_excerpt": "outputs/domain-corpus-review/curated-3149-r1/review-round-2/samples.json SHA-256 42ce65732c852d2f5e0d5730c8e9279c54329cd52b83757e1cff1b3d4b316d2b\nbatch-01: 12 independently scored cases\nbatch-02: 12 independently scored cases\nbatch-03: 12 independently scored cases\nbatch-04: 12 independently scored cases\nbatch-05: 12 independently scored cases\nbatch-06: 12 independently scored cases\nbatch-07: 12 independently scored cases\nbatch-08: 12 independently scored cases\nbatch-09: 2 independently scored cases\noutputs/domain-corpus-review/curated-3149-r1/review-round-2/samples.json SHA-256 42ce65732c852d2f5e0d5730c8e9279c54329cd52b83757e1cff1b3d4b316d2b\noutputs/domain-corpus-review/curated-3149-r1/review-round-2/ballots-round2.json SHA-256 4ac3fe46426510a1f79b99c2f1bc3d9876e285d8347915dffed2c3d17655994a"
    }
  ]
}
