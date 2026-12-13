## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は実行結果と残件を確認する。再投入した場合は新しいjob IDを宣言する。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8202877082855017152_2026-12-13T00-48-37-144982847Z_1848615_i4569-dpt-6bb0dd338-a1.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": null
    },
    {
      "job_id": "0-8202877082429527770_2026-12-13T00-48-37-570472229Z_1848655_i4569-convnext-6bb0dd338-a1.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    }
  ]
}
