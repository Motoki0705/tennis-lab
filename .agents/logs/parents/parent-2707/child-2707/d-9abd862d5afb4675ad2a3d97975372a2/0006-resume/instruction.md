## parent CLI が確認した待機結果

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は原因と残件を確認する。再投入した場合は新しいjob IDを宣言する。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203806699251663294_2026-12-02T06-35-00-748336705Z_4057555_i2707-trt-taq-motr-mix-fp32-trial1.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/temporal-trt-precision-7ce74a6be8007facec99932fdc2d193d673810fd/attempt-1/taq-motr-mix"
    },
    {
      "job_id": "0-8203806698905376945_2026-12-02T06-35-01-094623054Z_4057628_i2707-trt-memotr-fp32-trial1.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/temporal-trt-precision-7ce74a6be8007facec99932fdc2d193d673810fd/attempt-1/memotr"
    }
  ]
}
