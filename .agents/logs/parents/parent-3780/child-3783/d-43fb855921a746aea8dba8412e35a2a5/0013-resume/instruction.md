## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T195810Z_ba5fde9c7f01_annotation-record-repro-before-commit",
      "name": "annotation-record-repro-before-commit",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 56.767,
      "log": "[local path]",
      "log_excerpt": "ERROR: knowledge/runs/run-i3752-meiji-v6-statistics-readings/check-frozen-audit.py: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3752-meiji-v6-statistics-readings/compare.py: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3752-meiji-v6-statistics-readings/disappeared-cells.csv: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3752-meiji-v6-statistics-readings/interventions.py: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3752-meiji-v6-statistics-readings/measure.py: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3752-meiji-v6-statistics-readings/openapi-diff.json: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3752-meiji-v6-statistics-readings/receipts.json: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3752-meiji-v6-statistics-readings/repro.sh: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3752-meiji-v6-statistics-readings/reviewed_sequence-policy.json: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3752-meiji-v6-statistics-readings/summary.json: removed file is missing its deletion record\nERROR: run-i3783-match-annotation-migration: new sequence must exceed base allocation 211 for tennis_scene\n919 nodes (861 run, 58 group) in [local path] — 15 error(s), 0 warning(s)."
    }
  ]
}
