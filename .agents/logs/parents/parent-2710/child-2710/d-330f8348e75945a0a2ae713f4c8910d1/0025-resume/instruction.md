## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は実行結果と残件を確認する。再投入した場合は新しいjob IDを宣言する。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203571528420797920_2026-12-04T23-54-31-579202079Z_221765_i2710-r3dg-prereset-reference.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203571528124214361_2026-12-04T23-54-31-875785638Z_221832_i2710-r3dg-prereset-screen-only.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203571527807485482_2026-12-04T23-54-32-192514517Z_221901_i2710-r3dg-prereset-dense-only.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    },
    {
      "job_id": "0-8203571527414353316_2026-12-04T23-54-32-585646683Z_221997_i2710-r3dg-prereset-screen-and-dense.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    }
  ]
}
