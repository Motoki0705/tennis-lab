## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T045816Z_bac503da8dba_i3445-bf16-resume",
      "name": "i3445-bf16-resume",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1993.237,
      "log": "[local path]",
      "log_excerpt": "2026-12-04T04:58:18+00:00 PREPARING\n{\"commit\": \"38022b9d39c583a2115ff92f8e03e9ab80aae66b\", \"lsf_job_id\": \"3511\", \"run_id\": \"20261204T045818Z-6cfa\", \"session\": \"event-vlm-sft-i3445-bf16-resume-38022b9d\", \"status\": \"gdrive:tennis_lab/operations/meiji-ia/event-vlm-sft-i3445-bf16-resume-38022b9d/20261204T045818Z-6cfa/status.json\"}\n2026-12-04T05:00:05+00:00 preflight\n2026-12-04T05:00:59+00:00 running\n2026-12-04T05:30:13+00:00 finalizing\n2026-12-04T05:31:05+00:00 completed\namples\": 16, \"learning_rate\": 8.810810275638183e-05, \"loss\": 0.10210565594602222, \"step\": 16, \"supervised_tokens\": 242, \"tokens\": 44514, \"update_seconds\": 60.352915327996016, \"visual_tokens\": 40260}], \"updates_sha256\": \"69dc3aa291ea780f0b294f0764ad36a6cd35d5c34f240d93c027b05bb4df97a7\", \"utilization_with_compute_process_pct\": {\"max\": 100.0, \"mean\": 48.51724137931034, \"median\": 16.0, \"samples\": 29}}"
    }
  ]
}
