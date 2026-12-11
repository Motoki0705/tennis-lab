## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T094921Z_9b7f5319ea74_entropy-4336-prepush-and-resume",
      "name": "entropy-4336-prepush-and-resume",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 669.374,
      "log": "[local path]",
      "log_excerpt": "id\": \"video_000/clip_012/oracle_gt/e011\", \"task\": \"a1\"}, {\"completion_lengths\": [1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024], \"prompt_token_count\": 1311, \"prompt_token_ids_sha256\": \"84d91916731363a02412cfaff7c0091824e279be5eb3ff1ca37a3d40a529c199\", \"question_id\": \"net_zone_player_count:a31e919030575eb2\", \"task\": \"db_qa\"}]}  OmegaConf.register_new_resolver(\"tennis_dataset\", dataset_output_path)"
    }
  ]
}
