## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T194352Z_563e35ff1105_i4067-offline-pinned-decoder-media-retry",
      "name": "i4067-offline-pinned-decoder-media-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 62.236,
      "log": "[local path]",
      "log_excerpt": "  OmegaConf.register_new_resolver(HYDRA_PATH_RESOLVER, resolve_hydra_path)\n/mnt/wsl/tennis-data/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-3911-issue-4067-primary/event_vlm/analyze/serving/i4067/strict-parity-followup/evaluator/src/tasks/ball_refiner_3d/configuration/core.py:34: UserWarning: register_new_resolver() is deprecated and will be removed in a future release.\nUse register_resolver() instead.\nSee https://github.com/hydra-ecosystem/omegaconf/issues/426 for migration instructions.\n\n  OmegaConf.register_new_resolver(_name, _resolver)\nPreflight decoded 64 requests and verified 51 staged Web files in 53.86s.\nGPU used 857.26s; 1700s reserved for the two first retries; limit 3600s.\n[history] retaining 12 inconsistent jobs; inspect with list --include-expired (history=inconsistent)\nqueued: 0-8203154505406591403_2026-12-09T19-44-54-593408596Z_3301981_i4067-m2-base-offline24-media.job\n[history] retaining 12 inconsistent jobs; inspect with list --include-expired (history=inconsistent)\nqueued: 0-8203154504980863767_2026-12-09T19-44-55-019136232Z_3302029_i4067-m2-a1-e03-offline24-media.job"
    }
  ]
}
