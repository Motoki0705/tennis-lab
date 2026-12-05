## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T000027Z_903acc96d80a_i3445-tool-resume",
      "name": "i3445-tool-resume",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 604.327,
      "log": "[local path]",
      "log_excerpt": "2026-12-05T00:00:28+00:00 PREPARING\n{\"commit\": \"e19cf055d5c41417b3fb229124380d05758edd81\", \"lsf_job_id\": \"3562\", \"run_id\": \"20261205T000028Z-017d\", \"session\": \"event-vlm-sft-i3445-tool-resume-e19cf055\", \"status\": \"gdrive:tennis_lab/operations/meiji-ia/event-vlm-sft-i3445-tool-resume-e19cf055/20261205T000028Z-017d/status.json\"}\n2026-12-05T00:02:16+00:00 preflight\n2026-12-05T00:03:08+00:00 running\n2026-12-05T00:10:07+00:00 completed\n, {\"epoch\": 1, \"examples\": 16, \"learning_rate\": 0.0001, \"loss\": 0.06790599331711278, \"step\": 3, \"supervised_tokens\": 825, \"tokens\": 48831, \"update_seconds\": 65.70300359698012, \"visual_tokens\": 39160}], \"updates_sha256\": \"152ca6a18312b69ae9ab836c0019db5674b335de41b82ffd924d4bd4d974ab86\", \"utilization_with_compute_process_pct\": {\"max\": 100.0, \"mean\": 33.333333333333336, \"median\": 0.0, \"samples\": 6}}"
    }
  ]
}
