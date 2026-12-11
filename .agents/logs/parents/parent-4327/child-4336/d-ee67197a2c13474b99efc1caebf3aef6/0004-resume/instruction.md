## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T092450Z_6970c399b925_entropy-4336-prepush-jpegs",
      "name": "entropy-4336-prepush-jpegs",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 224.927,
      "log": "[local path]",
      "log_excerpt": "..............................                                           [ 29%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 33%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 47%]\n.....................                                                    [ 60%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 60%]\ntests/e2e/development/test_license_documents.py ........................ [ 75%]\n.......                                                                  [ 79%]\ntests/e2e/development/test_readme_layout.py ............................ [ 96%]\n.....                                                                    [100%]\n\n======================= 163 passed in 220.62s (0:03:40) ========================\nPre-push pytest exited 0 in 224.78s"
    },
    {
      "job_id": "20261211T092450Z_2e24fdd25ecc_entropy-4336-pinned-val-cpu",
      "name": "entropy-4336-pinned-val-cpu",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 26.522,
      "log": "[local path]",
      "log_excerpt": "  OmegaConf.register_new_resolver(HYDRA_PATH_RESOLVER, resolve_hydra_path)\n/hpc_share/$USER/entropy-4336.oI3WeS4G/preflight-2b0d51881/src/tasks/ball_refiner_3d/configuration/core.py:34: UserWarning: register_new_resolver() is deprecated and will be removed in a future release.\nUse register_resolver() instead.\nSee https://github.com/hydra-ecosystem/omegaconf/issues/426 for migration instructions.\n\n  OmegaConf.register_new_resolver(_name, _resolver)\n[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`\nideo processing does not apply the per-frame pixel cap the reference implementation (qwen-vl-utils) applies, so some videos cost far more tokens than they would there. In v5.22 the capped behavior will become the default and `cap_pixels_per_frame` will be removed. Pass `cap_pixels_per_frame=True` to adopt the reference behavior now, or `False` to keep the current behavior and silence this warning.\n[transformers] Kwargs passed to `processor.__call__` have to be in `processor_kwargs` dict, not in `**kwargs`\n{\"task\": \"a1\", \"question_id\": \"video_000/clip_012/oracle_gt/e011\", \"prompt_token_count\": 3774, \"prompt_token_ids_sha256\": \"eeafbf46a366e5dd98c8a80a50401f58a5d524abc1feaa5909881eb036f5837b\", \"input_fields\": [\"attention_mask\", \"input_ids\", \"mm_token_type_ids\", \"pixel_values_videos\", \"video_grid_thw\"]}\n{\"task\": \"db_qa\", \"question_id\": \"contact_classification:472ad0ea4797d22f\", \"prompt_token_count\": 4523, \"prompt_token_ids_sha256\": \"699b6d60e332f1e5b2acc3b791851de530b645a543b790c70c17e2405d58bac9\", \"input_fields\": [\"attention_mask\", \"input_ids\", \"mm_token_type_ids\", \"pixel_values_videos\", \"video_grid_thw\"]}\n{\"task\": \"db_qa\", \"question_id\": \"net_zone_player_count:a31e919030575eb2\", \"prompt_token_count\": 1311, \"prompt_token_ids_sha256\": \"84d91916731363a02412cfaff7c0091824e279be5eb3ff1ca37a3d40a529c199\", \"input_fields\": [\"attention_mask\", \"input_ids\", \"mm_token_type_ids\", \"pixel_values_videos\", \"video_grid_thw\"]}"
    }
  ]
}
