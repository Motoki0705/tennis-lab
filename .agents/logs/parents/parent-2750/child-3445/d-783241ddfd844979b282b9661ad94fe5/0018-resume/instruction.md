## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T102201Z_a301f797249e_i3445-bf16-flash2",
      "name": "i3445-bf16-flash2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1355.961,
      "log": "[local path]",
      "log_excerpt": "2026-12-04T10:22:02+00:00 PREPARING\n{\"commit\": \"38022b9d39c583a2115ff92f8e03e9ab80aae66b\", \"lsf_job_id\": \"3531\", \"run_id\": \"20261204T102202Z-9343\", \"session\": \"event-vlm-sft-i3445-bf16-flash2-38022b9d-py311\", \"status\": \"gdrive:tennis_lab/operations/meiji-ia/event-vlm-sft-i3445-bf16-flash2-38022b9d-py311/20261204T102202Z-9343/status.json\"}\n2026-12-04T10:23:50+00:00 preflight\n2026-12-04T10:24:42+00:00 running\n2026-12-04T10:44:13+00:00 completed\namples\": 16, \"learning_rate\": 8.810810275638183e-05, \"loss\": 0.1017331650927047, \"step\": 16, \"supervised_tokens\": 242, \"tokens\": 44514, \"update_seconds\": 59.161739577073604, \"visual_tokens\": 40260}], \"updates_sha256\": \"cc200b7d5ee0f795c874b4c4ab603c2b49e3abbfebd17594964cc2bff09eeff1\", \"utilization_with_compute_process_pct\": {\"max\": 100.0, \"mean\": 78.47368421052632, \"median\": 100.0, \"samples\": 19}}"
    }
  ]
}
