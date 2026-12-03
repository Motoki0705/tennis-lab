## parent CLI が確認した待機結果

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は原因と残件を確認する。再投入した場合は新しいjob IDを宣言する。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203804702936148826_2026-12-02T07-08-17-063851173Z_170498_i2707-trt-taq-motr-mix-fp32-trial2.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/temporal-trt-precision-bf6e2cde2127e7705f554ff2a392d40577f9dbf9/attempt-2/taq-motr-mix"
    },
    {
      "job_id": "0-8203804702342456112_2026-12-02T07-08-17-657543887Z_170600_i2707-trt-memotr-fp32-trial2.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/temporal-trt-precision-bf6e2cde2127e7705f554ff2a392d40577f9dbf9/attempt-2/memotr"
    }
  ]
}
