## parent CLI が確認した待機結果

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は原因と残件を確認する。再投入した場合は新しいjob IDを宣言する。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203808422568483756_2026-12-02T06-06-17-431516243Z_3689927_i2707-trt-taq-motr-mix-diagnosis.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/temporal-trt-diagnosis-80d1fbf9746371f60ddb505d596d5797a22d0849/taq-motr-mix"
    },
    {
      "job_id": "0-8203808422162269921_2026-12-02T06-06-17-837730078Z_3690133_i2707-trt-memotr-diagnosis.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/temporal-trt-diagnosis-80d1fbf9746371f60ddb505d596d5797a22d0849/memotr"
    }
  ]
}
