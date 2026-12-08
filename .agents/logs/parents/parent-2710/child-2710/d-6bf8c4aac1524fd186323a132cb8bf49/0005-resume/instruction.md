## parent CLI が確認した待機結果

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は原因と残件を確認する。再投入した場合は新しいjob IDを宣言する。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203809924496433931_2026-12-02T05-41-15-503566068Z_3415822_i2710-w2-mpm-rain-v3.job",
      "state": "failed",
      "exit_code": 134,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203809924117494487_2026-12-02T05-41-15-882505512Z_3415872_i2710-w2-mpm-fog-v3.job",
      "state": "failed",
      "exit_code": 134,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203809923754167353_2026-12-02T05-41-16-245832646Z_3415997_i2710-w2-b00-3dgs-100-v1.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203809923405074828_2026-12-02T05-41-16-594925171Z_3416193_i2710-w2-b00-2dgs-100-v1.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    }
  ]
}
