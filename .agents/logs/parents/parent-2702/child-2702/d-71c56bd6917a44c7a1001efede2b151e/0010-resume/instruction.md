## parent CLI が確認した待機結果

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は原因と残件を確認する。再投入した場合は新しいjob IDを宣言する。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203834137104940380_2026-12-01T22-57-42-895059619Z_17900_i2702-codino-swin-l-trt-build-b1-ws2.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203834136953920219_2026-12-01T22-57-43-046079780Z_17937_i2702-codino-swin-l-trt-parity-b1-ws2.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203834136799571889_2026-12-01T22-57-43-200428110Z_17976_i2702-codino-vit-l-trt-build-b1-ws2.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203834136630852451_2026-12-01T22-57-43-369147548Z_18121_i2702-codino-vit-l-trt-parity-b1-ws2.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    }
  ]
}
