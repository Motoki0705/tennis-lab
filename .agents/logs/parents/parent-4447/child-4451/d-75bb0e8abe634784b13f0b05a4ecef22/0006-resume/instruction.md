## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261213T135516Z_f4cf5f6d5136_grpo-4451-kl-reset-prepush-resume",
      "name": "grpo-4451-kl-reset-prepush-resume",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 43.816,
      "log": "[local path]",
      "log_excerpt": "collected 225 items / 2 errors\n==================================== ERRORS ====================================\n________ ERROR collecting tests/unit/utils/configuration/test_audit.py _________\n    raise ValueError(\nE   ValueError: src.tasks.event_vlm.rl.config.GrpoConfig.reference_reset_kl_threshold declares a Python runtime default; defaults must be composition-owned.\n______ ERROR collecting tests/unit/utils/configuration/test_contracts.py _______\n    raise ValueError(\nE   ValueError: src.tasks.event_vlm.rl.config.GrpoConfig.reference_reset_kl_threshold declares a Python runtime default; defaults must be composition-owned.\nERROR tests/unit/utils/configuration/test_audit.py - ValueError: src.tasks.ev...\nERROR tests/unit/utils/configuration/test_contracts.py - ValueError: src.task...\n!!!!!!!!!!!!!!!!!!! Interrupted: 2 errors during collection !!!!!!!!!!!!!!!!!!!!\n============================== 2 errors in 38.35s =============================="
    }
  ]
}
