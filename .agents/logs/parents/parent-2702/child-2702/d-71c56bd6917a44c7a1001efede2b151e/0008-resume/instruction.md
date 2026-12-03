## parent CLI が確認した待機結果

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は原因と残件を確認する。再投入した場合は新しいjob IDを宣言する。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203849508824931674_2026-12-01T18-41-31-175068325Z_1969188_i2702-codino-swin-l-pt16-accuracy.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203849508523323400_2026-12-01T18-41-31-476676599Z_1969251_i2702-codino-swin-l-pt16-speed-b1.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203849508221893354_2026-12-01T18-41-31-778106645Z_1969349_i2702-codino-swin-l-trt-build-b1.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203849507935095348_2026-12-01T18-41-32-064904651Z_1969568_i2702-codino-swin-l-trt-parity-b1.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203849507620069450_2026-12-01T18-41-32-379930549Z_1969645_i2702-codino-vit-l-pt16-accuracy.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203849507303088931_2026-12-01T18-41-32-696911068Z_1969716_i2702-codino-vit-l-pt16-speed-b1.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203849506968364051_2026-12-01T18-41-33-031635948Z_1969793_i2702-codino-vit-l-trt-build-b1.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203849506644061788_2026-12-01T18-41-33-355938211Z_1969874_i2702-codino-vit-l-trt-parity-b1.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203849506324935219_2026-12-01T18-41-33-675064780Z_1969976_i2702-codino-swin-l-cuda-precision-b1.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203849505996545949_2026-12-01T18-41-34-003454050Z_1970050_i2702-codino-vit-l-cuda-precision-b1.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    }
  ]
}
