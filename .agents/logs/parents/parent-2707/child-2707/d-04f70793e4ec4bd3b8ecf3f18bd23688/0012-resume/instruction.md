## parent CLI が確認した待機結果

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は原因と残件を確認する。再投入した場合は新しいjob IDを宣言する。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203827352226641325_2026-12-02T00-50-47-773358674Z_1033972_i2707-taq-motr-mix-pt16-smoke.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/meiji-temporal-detr-detection/gpu-qualification-e2e549e6bbfd7f403c8c5add01c41bad944ba162/taq-motr-mix/pt16"
    },
    {
      "job_id": "0-8203827351759740309_2026-12-02T00-50-48-240259690Z_1034075_i2707-taq-motr-mix-trt16-smoke.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/meiji-temporal-detr-detection/gpu-qualification-e2e549e6bbfd7f403c8c5add01c41bad944ba162/taq-motr-mix/trt16"
    },
    {
      "job_id": "0-8203827351305070554_2026-12-02T00-50-48-694929445Z_1034198_i2707-memotr-pt16-smoke.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/meiji-temporal-detr-detection/gpu-qualification-e2e549e6bbfd7f403c8c5add01c41bad944ba162/memotr/pt16"
    },
    {
      "job_id": "0-8203827350788308513_2026-12-02T00-50-49-211691486Z_1034290_i2707-memotr-trt16-smoke.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/meiji-temporal-detr-detection/gpu-qualification-e2e549e6bbfd7f403c8c5add01c41bad944ba162/memotr/trt16"
    }
  ]
}
