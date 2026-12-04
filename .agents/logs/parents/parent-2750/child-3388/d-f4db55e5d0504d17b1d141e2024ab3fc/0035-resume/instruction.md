## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T051131Z_246f46421f93_eval-3388-watch-m4-profile",
      "name": "eval-3388-watch-m4-profile",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 4503.136,
      "log": "[local path]",
      "log_excerpt": "verified_worktree_head=47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9 recursive_submodules=6\nprepared_run=20261204T051122Z-6c85 commit=47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9 gpu_wall_limit_minutes=75\nNVIDIA A100 80GB PCIe, 61267 MiB, 0 %\n      2 PEND\n      2 PSUSP\n      1 RUN\nprofile_run_id=20261204T051122Z-6c85 lsf_job=3514\nended(3514): Wait condition satisfied\n{\"exit_code\": 0, \"lsf_job_id\": \"3514\", \"outputs\": {\"drive_path\": \"outputs/event_vlm/evaluate/a0-profile/20261204T051122Z-6c85\", \"last_saved_at\": \"2026-12-04T06:26:30Z\"}, \"reason\": null, \"run_id\": \"20261204T051122Z-6c85\", \"state\": \"completed\"}\n{\"highest_observed_throughput\": \"24seq-8192tokens-mtp0\", \"val_seconds_at_3501_mean_generation_length\": 12107.878982683258}\nprofile_artifacts=verified\nmonitor_exit=0"
    }
  ]
}
