## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は実行結果と残件を確認する。再投入した場合は新しいjob IDを宣言する。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203593587802379613_2026-12-04T17-46-52-197620386Z_3389854_i2710-r3dg-density-screen-only-3000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203593587461135716_2026-12-04T17-46-52-538864283Z_3390058_i2710-r3dg-density-screen-only-6000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203593587111313997_2026-12-04T17-46-52-888686002Z_3390308_i2710-r3dg-density-dense-only-3000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203593586801430086_2026-12-04T17-46-53-198569913Z_3390411_i2710-r3dg-density-dense-only-6000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203593586461761912_2026-12-04T17-46-53-538238087Z_3390510_i2710-r3dg-density-screen-and-dense-3000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203593586104985573_2026-12-04T17-46-53-895014426Z_3390657_i2710-r3dg-density-screen-and-dense-6000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203593585707427863_2026-12-04T17-46-54-292572136Z_3390874_i2710-r3dg-density-all-psnr.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203593418380038126_2026-12-04T17-49-41-619961873Z_3451700_i2710-r3dg-density-reference-psnr-retry.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    }
  ]
}
