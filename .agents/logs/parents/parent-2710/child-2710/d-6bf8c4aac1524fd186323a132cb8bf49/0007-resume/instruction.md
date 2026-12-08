## parent CLI が確認した待機結果

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は原因と残件を確認する。再投入した場合は新しいjob IDを宣言する。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203808697816705422_2026-12-02T06-01-42-183294577Z_3643664_i2710-w2-sds-small-rain-v1.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203808697293146537_2026-12-02T06-01-42-706853462Z_3643807_i2710-w2-sds-small-fog-v1.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203808696798083230_2026-12-02T06-01-43-201916769Z_3643661_i2710-w2-b00-tsdf-100-stream.job",
      "state": "cancelled",
      "exit_code": 143,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    }
  ]
}
