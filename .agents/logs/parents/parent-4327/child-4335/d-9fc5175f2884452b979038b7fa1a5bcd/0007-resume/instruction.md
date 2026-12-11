## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261211T100702Z_4fa95d0818df_issue4335-merge-verify-and-replay",
      "name": "issue4335-merge-verify-and-replay",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 418.921,
      "log": "[local path]",
      "log_excerpt": "  OmegaConf.register_new_resolver(\"tennis_run_id\", new_run_id, use_cache=True)\n/hpc_share/ee241098/rl-readiness-4335-40aac46b6279/validation/f64293aa9c30/checkout/src/utils/hydra.py:192: UserWarning: register_new_resolver() is deprecated and will be removed in a future release.\nUse register_resolver() instead.\nSee https://github.com/hydra-ecosystem/omegaconf/issues/426 for migration instructions.\n\n  OmegaConf.register_new_resolver(HYDRA_PATH_RESOLVER, resolve_hydra_path)\n/hpc_share/ee241098/rl-readiness-4335-40aac46b6279/validation/f64293aa9c30/checkout/src/tasks/ball_refiner_3d/configuration/core.py:34: UserWarning: register_new_resolver() is deprecated and will be removed in a future release.\nUse register_resolver() instead.\nSee https://github.com/hydra-ecosystem/omegaconf/issues/426 for migration instructions.\n\n  OmegaConf.register_new_resolver(_name, _resolver)\n{\"head\": \"f64293aa9c30d7d70fb014e61b4ee1b33c682be4\", \"original_smoke_head\": \"9efeae9da6ddb8e78b28c70b53aa3c7a47bee4a2\", \"lsf_job_id\": 4294, \"questions\": 4, \"completions\": 32, \"cpu_replay\": \"completed\", \"shared_schema\": \"verified\"}"
    }
  ]
}
