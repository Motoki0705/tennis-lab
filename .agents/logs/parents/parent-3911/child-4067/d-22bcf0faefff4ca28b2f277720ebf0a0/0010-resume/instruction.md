## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は実行結果と残件を確認する。再投入した場合は新しいjob IDを宣言する。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203165672090017091_2026-12-09T16-38-47-909982908Z_2172920_i4067-bf16-m2-base-parity64-render-enabled.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203165671645059819_2026-12-09T16-38-48-354940180Z_2172962_i4067-bf16-m2-a1-e03-parity64-render-enabled.job",
      "state": "failed",
      "exit_code": 1,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203165671209466014_2026-12-09T16-38-48-790533985Z_2173005_i4067-bf16-m2-a1-e03-golden-render-enabled.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203165670750088593_2026-12-09T16-38-49-249911406Z_2173046_i4067-bf16-m2-mixed-e01-golden-render-enabled.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203165670278697148_2026-12-09T16-38-49-721302851Z_2173231_i4067-bf16-m2-grpo-runA-e01-golden-render-enabled.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203165669825455409_2026-12-09T16-38-50-174544590Z_2173394_i4067-lora-m2-base-golden-render-enabled.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8203165669369459882_2026-12-09T16-38-50-630540117Z_2173485_i4067-lora-training-base-m2-grpo-runA-e01-golden-render-enabled.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    }
  ]
}
