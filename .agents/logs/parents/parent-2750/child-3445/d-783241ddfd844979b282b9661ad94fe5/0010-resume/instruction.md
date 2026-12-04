## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T033217Z_a5c180b33382_i3445-bf16-base",
      "name": "i3445-bf16-base",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 4980.57,
      "log": "[local path]",
      "log_excerpt": "2026-12-04T03:51:48+00:00 WAIT own jobs [3500 RUN cpu m5-3478-weights; 3501 RUN gpu tl-20261204T032149Z-8e76; 3508 RUN cpu m5-3478-renderer; 3503 PEND gpu tl-20261204T033956Z-27fe; ] other GPU jobs []\n2026-12-04T03:53:30+00:00 WAIT own jobs [3500 RUN cpu m5-3478-weights; 3501 RUN gpu tl-20261204T032149Z-8e76; 3503 PEND gpu tl-20261204T033956Z-27fe; 3509 PEND cpu m5-3478-renderer; ] other GPU jobs []\n2026-12-04T03:54:20+00:00 WAIT own jobs [3500 RUN cpu m5-3478-weights; 3501 RUN gpu tl-20261204T032149Z-8e76; 3509 RUN cpu m5-3478-renderer; 3503 PEND gpu tl-20261204T033956Z-27fe; ] other GPU jobs []\n2026-12-04T03:55:10+00:00 WAIT own jobs [3500 RUN cpu m5-3478-weights; 3501 RUN gpu tl-20261204T032149Z-8e76; 3503 PEND gpu tl-20261204T033956Z-27fe; ] other GPU jobs []\n2026-12-04T04:14:22+00:00 WAIT own jobs [3501 RUN gpu tl-20261204T032149Z-8e76; 3503 PEND gpu tl-20261204T033956Z-27fe; ] other GPU jobs []\n2026-12-04T04:25:13+00:00 WAIT own jobs [3503 RUN gpu tl-20261204T033956Z-27fe; ] other GPU jobs []\n2026-12-04T04:31:04+00:00 PREPARING\n{\"commit\": \"38022b9d39c583a2115ff92f8e03e9ab80aae66b\", \"lsf_job_id\": \"3510\", \"run_id\": \"20261204T043104Z-1eff\", \"session\": \"event-vlm-sft-i3445-bf16-base-38022b9d\", \"status\": \"gdrive:tennis_lab/operations/meiji-ia/event-vlm-sft-i3445-bf16-base-38022b9d/20261204T043104Z-1eff/status.json\"}\n2026-12-04T04:32:52+00:00 preflight\n2026-12-04T04:33:45+00:00 running\n2026-12-04T04:54:59+00:00 completed\ntep\": 2, \"supervised_tokens\": 250, \"tokens\": 43153, \"update_seconds\": 57.799515033955686, \"visual_tokens\": 38940}, {\"epoch\": 1, \"examples\": 16, \"learning_rate\": 0.0001, \"loss\": 0.6489499582344269, \"step\": 3, \"supervised_tokens\": 249, \"tokens\": 43375, \"update_seconds\": 58.775825000950135, \"visual_tokens\": 39160}], \"updates_sha256\": \"23f7b99b7af84b71817159345949151d4d9d2278ffc71cfb8b1fc927d50e430f\"}"
    }
  ]
}
