## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T114337Z_12fad5835e68_i3445-tool-smoke",
      "name": "i3445-tool-smoke",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 21079.54,
      "log": "[local path]",
      "log_excerpt": "2026-12-04T14:46:34+00:00 WAIT OWN jobs [3546 RUN gpu tl-20261204T123158Z-1c20; 3549 PEND gpu tl-20261204T132758Z-1d06; ] other GPU jobs []\n2026-12-04T14:54:57+00:00 WAIT OWN jobs [3546 RUN gpu tl-20261204T123158Z-1c20; 3549 PEND gpu tl-20261204T132758Z-1d06; 3552 PEND gpu tl-20261204T145217Z-5f35; ] other GPU jobs []\n2026-12-04T14:56:37+00:00 WAIT OWN jobs [3546 RUN gpu tl-20261204T123158Z-1c20; 3549 PEND gpu tl-20261204T132758Z-1d06; 3552 PEND gpu tl-20261204T145217Z-5f35; 3553 PEND gpu tl-20261204T145446Z-551e; ] other GPU jobs []\n2026-12-04T16:53:38+00:00 WAIT OWN jobs [3549 RUN gpu tl-20261204T132758Z-1d06; 3552 PEND gpu tl-20261204T145217Z-5f35; 3553 PEND gpu tl-20261204T145446Z-551e; ] other GPU jobs []\n2026-12-04T17:13:40+00:00 WAIT OWN jobs [3552 RUN gpu tl-20261204T145217Z-5f35; 3553 PEND gpu tl-20261204T145446Z-551e; ] other GPU jobs []\n2026-12-04T17:17:49+00:00 WAIT OWN jobs [3553 RUN gpu tl-20261204T145446Z-551e; ] other GPU jobs []\n2026-12-04T17:20:20+00:00 PREPARING\n{\"commit\": \"e19cf055d5c41417b3fb229124380d05758edd81\", \"lsf_job_id\": \"3555\", \"run_id\": \"20261204T172020Z-a8a4\", \"session\": \"event-vlm-sft-i3445-tool-smoke-e19cf055\", \"status\": \"gdrive:tennis_lab/operations/meiji-ia/event-vlm-sft-i3445-tool-smoke-e19cf055/20261204T172020Z-a8a4/status.json\"}\n2026-12-04T17:22:18+00:00 preflight\n2026-12-04T17:23:10+00:00 running\n2026-12-04T17:34:33+00:00 completed\nkens\": 38940}, {\"epoch\": 1, \"examples\": 16, \"learning_rate\": 0.0001, \"loss\": 0.06790599331711278, \"step\": 3, \"supervised_tokens\": 825, \"tokens\": 48831, \"update_seconds\": 65.62077727296855, \"visual_tokens\": 39160}], \"updates_sha256\": \"d31a8ef717387667cc01b9643acdc5060e78aeb660b8b1e838b337a04188a91f\", \"utilization_with_compute_process_pct\": {\"max\": 100.0, \"mean\": 27.0, \"median\": 0.0, \"samples\": 11}}"
    }
  ]
}
