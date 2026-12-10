## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T235443Z_20805c86f45c_issue-4033-synthetic-premerge",
      "name": "issue-4033-synthetic-premerge",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 160.173,
      "log": "[local path]",
      "log_excerpt": "synthetic fixture exit=0 seconds=59.62\nsynthetic ingest-audit exit=0 seconds=4.17\nsynthetic prepare exit=1 seconds=36.44\nsynthetic statistics-annotated exit=0 seconds=9.14\nsynthetic summary\n{\"receipt\":\"ingest.json\"}\n{\"receipt\":\"hitter.json\"}\n{\"receipt\":\"geometry.json\"}\n{\"receipt\":\"identity.json\"}\n{\"receipt\":\"statistics-annotated.json\",\"mode\":\"annotated_sequence\",\"clip_count\":3,\"clips_by_split\":{\"test\":3},\"cell_status_counts\":{\"unavailable\":2454}}"
    },
    {
      "job_id": "20261208T235443Z_5cd8109573ed_issue-4033-match001-control",
      "name": "issue-4033-match001-control",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 432.198,
      "log": "[local path]",
      "log_excerpt": "control facts-audit exit=0 seconds=31.16\ncontrol derive-policy exit=0 seconds=4.56\ncontrol statistics-reviewed-policy exit=0 seconds=42.34\ncontrol summary\n{\"receipt\":\"ingest.json\"}\n{\"receipt\":\"hitter.json\"}\n{\"receipt\":\"geometry.json\"}\n{\"receipt\":\"identity.json\"}\n{\"receipt\":\"outcome-gt.json\",\"label_source_kinds\":{\"ai_draft\":32,\"human_corrected\":8,\"human_reviewed\":29},\"sequence_binding_holds\":{},\"sequence_terminal_holds\":{\"human_review_conflict\":1}}\n{\"receipt\":\"positioning.json\"}\n{\"receipt\":\"statistics-reviewed-policy.json\",\"mode\":\"reviewed_sequence\",\"clip_count\":69,\"clips_by_split\":{\"test\":11,\"train\":47,\"val\":11},\"cell_status_counts\":{\"complete\":272,\"partial\":1473,\"unavailable\":1667},\"fact_policy_sha256\":\"75724b56e7a755ca94cfbf4461b7ec09d497731f292519d8c45cc079d1f507c4\"}\n{\"receipt\":\"statistics-reviewed-strict.json\",\"mode\":\"reviewed_sequence\",\"clip_count\":69,\"clips_by_split\":{\"test\":11,\"train\":47,\"val\":11},\"cell_status_counts\":{\"complete\":272,\"partial\":1473,\"unavailable\":1667}}"
    }
  ]
}
