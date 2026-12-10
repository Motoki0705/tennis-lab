## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は実行結果と残件を確認する。再投入した場合は新しいjob IDを宣言する。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203611762252622244_2026-12-04T12-43-57-747377755Z_1039289_i2710-gsir-prod-geometry-10000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203611761938859781_2026-12-04T12-43-58-061140218Z_1039507_i2710-gsir-prod-geometry-12500.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203611761634614038_2026-12-04T12-43-58-365385961Z_1039607_i2710-gsir-prod-geometry-15000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203611761279723945_2026-12-04T12-43-58-720276054Z_1039677_i2710-gsir-prod-geometry-18000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203611760998256179_2026-12-04T12-43-59-001743820Z_1039902_i2710-gsir-prod-geometry-21000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203611760702682132_2026-12-04T12-43-59-297317867Z_1039971_i2710-gsir-prod-geometry-24000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203611760402659756_2026-12-04T12-43-59-597340243Z_1040045_i2710-gsir-prod-geometry-27000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203611760075273279_2026-12-04T12-43-59-924726720Z_1040118_i2710-gsir-prod-geometry-30000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203611759766000373_2026-12-04T12-44-00-233999626Z_1040361_i2710-gsir-prod-shadow-30000.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    }
  ]
}
