## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T221459Z_f906de5d1d5a_c23-review-code-prepush",
      "name": "c23-review-code-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 263.916,
      "log": "[local path]",
      "log_excerpt": "run agents-documentation ('knowledge/runs/run-i3449-sequence-error-propagation/README.md' matches '**[local path]')\nrun knowledge-reproduction ('knowledge/runs/run-i3449-sequence-error-propagation/README.md' matches 'knowledge/runs/**')\nrun public-documentation ('knowledge/runs/run-i3449-sequence-error-propagation/README.md' matches '*.md')"
    },
    {
      "job_id": "20261203T222132Z_691a92607596_c23-review-archive-audit",
      "name": "c23-review-archive-audit",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2819.578,
      "log": "[local path]",
      "log_excerpt": "Auditing archived DB rows and split statistics for E4-1-s43\nAuditing archived DB rows and split statistics for E4-1-s44\nAuditing archived DB rows and split statistics for E4-2-s42\nAuditing archived DB rows and split statistics for E4-2-s43\nAuditing archived DB rows and split statistics for E4-2-s44\nAuditing archived DB rows and split statistics for E4-3-s42\nAuditing archived DB rows and split statistics for E4-3-s43\nAuditing archived DB rows and split statistics for E4-3-s44\nAuditing archived DB rows and split statistics for E4-5-s42\nAuditing archived DB rows and split statistics for E4-5-s43\nAuditing archived DB rows and split statistics for E4-5-s44\nc2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945\", \"development-reference-audit.json\": \"c9cce718a03824ee58e32a4ce67bab2b10fd056aafa6e63b3f6347bf5459d8a5\", \"scope-audit.jsonl\": \"2e0bd42d925748353d54b5898ab8b1e8c8ad6a1c29643d07b5c3023912742432\"}, \"prior_wall_seconds\": 6695.0, \"replays\": 0, \"status\": \"passed\", \"test_reference_batches\": 0, \"test_scopes\": 96, \"test_split_cells_compared\": 145082}"
    }
  ]
}
