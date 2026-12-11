## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T093758Z_2b569bd8f522_entropy-4336-smoke-sampler",
      "name": "entropy-4336-smoke-sampler",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 469.953,
      "log": "[local path]",
      "log_excerpt": " \"utilization_pct\": 0, \"power_w\": 53.65, \"compute_pids\": [], \"foreign_pids\": []}], \"blocked_by\": []}, \"device\": \"NVIDIA A100 80GB PCIe\", \"foreign_process_detections\": 0, \"peak_memory_mib\": 9459}, \"drive_record\": \"operations/meiji-ia/rl-readiness-4336/20261211T093800Z-e849\", \"outputs\": {\"drive_path\": \"outputs/event_vlm/rl-readiness/token-entropy-smoke/20261211T093800Z-e849\", \"last_saved_at\": null}}\n11\", \"task\": \"a1\"}, {\"completion_lengths\": [1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024], \"prompt_token_count\": 1311, \"prompt_token_ids_sha256\": \"84d91916731363a02412cfaff7c0091824e279be5eb3ff1ca37a3d40a529c199\", \"question_id\": \"net_zone_player_count:a31e919030575eb2\", \"task\": \"db_qa\"}]}[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`\nTraceback (most recent call last):\n    scored, error = score_prompt(pending)\nRuntimeError: Invalid device argument "
    }
  ]
}
