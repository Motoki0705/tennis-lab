## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T082128Z_390f900759c7_meiji-3474-m3-expandable",
      "name": "meiji-3474-m3-expandable",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1342.371,
      "log": "[local path]",
      "log_excerpt": "verified_submodule=third_party/nht commit=bf05cd79b54475752fee8d8ebd19d743c5fa542f\nsetup_step=submodule:gsplat seconds=1.159 exit_code=0\nverified_submodule=gsplat commit=c8d5acd22314c1c1144a30e635e08d9c738a8b39\nsetup_step=submodule:gsplat/cuda/csrc/third_party/glm seconds=3.120 exit_code=0\nverified_submodule=gsplat/cuda/csrc/third_party/glm commit=e7970a8b26732f1b0df9690f7180546f8c30e48e\nsetup_step=git_integrity seconds=3.688 exit_code=0\nverified_worktree_head=b08ef053a23f77a69593830315a3a765dcf7e228 recursive_submodules=6\n{\"run_id\": \"20261204T082129Z-8c04\", \"lsf_job_id\": \"3526\", \"drive_record\": \"operations/meiji-ia/event-vlm-3474/20261204T082129Z-8c04\", \"record_synced_at\": \"2026-12-04T08:22:11Z\"}\nrun 20261204T082129Z-8c04, LSF 3526: submitted\nrun 20261204T082129Z-8c04, LSF 3526: running\nrun 20261204T082129Z-8c04, LSF 3526: completed\nIe\", \"memory_mib\": 10, \"utilization_pct\": 0, \"power_w\": 48.72, \"compute_pids\": [], \"foreign_pids\": []}, {\"name\": \"NVIDIA A100 80GB PCIe\", \"memory_mib\": 10, \"utilization_pct\": 0, \"power_w\": 48.62, \"compute_pids\": [], \"foreign_pids\": []}], \"blocked_by\": []}, \"device\": \"NVIDIA A100 80GB PCIe\", \"foreign_process_detections\": 0, \"peak_memory_mib\": 10}, \"head\": \"b08ef053a23f77a69593830315a3a765dcf7e228\"}"
    },
    {
      "job_id": "20261204T083019Z_60c7ff05e8ae_meiji-3474-m4-parser-fix",
      "name": "meiji-3474-m4-parser-fix",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2308.683,
      "log": "[local path]",
      "log_excerpt": "setup_step=submodule:gsplat seconds=1.254 exit_code=0\nverified_submodule=gsplat commit=c8d5acd22314c1c1144a30e635e08d9c738a8b39\nsetup_step=submodule:gsplat/cuda/csrc/third_party/glm seconds=2.809 exit_code=0\nverified_submodule=gsplat/cuda/csrc/third_party/glm commit=e7970a8b26732f1b0df9690f7180546f8c30e48e\nsetup_step=git_integrity seconds=3.673 exit_code=0\nverified_worktree_head=81d10af716db1dfbcdce83185a507ea939d96f89 recursive_submodules=6\n{\"run_id\": \"20261204T084147Z-2c9f\", \"lsf_job_id\": \"3529\", \"drive_record\": \"operations/meiji-ia/event-vlm-3474/20261204T084147Z-2c9f\", \"record_synced_at\": \"2026-12-04T08:42:29Z\"}\nrun 20261204T084147Z-2c9f, LSF 3529: submitted\nrun 20261204T084147Z-2c9f, LSF 3529: preflight\nrun 20261204T084147Z-2c9f, LSF 3529: running\nrun 20261204T084147Z-2c9f, LSF 3529: completed\n, \"memory_mib\": 10, \"utilization_pct\": 0, \"power_w\": 49.21, \"compute_pids\": [], \"foreign_pids\": []}, {\"name\": \"NVIDIA A100 80GB PCIe\", \"memory_mib\": 10, \"utilization_pct\": 0, \"power_w\": 49.09, \"compute_pids\": [], \"foreign_pids\": []}], \"blocked_by\": []}, \"device\": \"NVIDIA A100 80GB PCIe\", \"foreign_process_detections\": 0, \"peak_memory_mib\": 80501}, \"head\": \"81d10af716db1dfbcdce83185a507ea939d96f89\"}"
    }
  ]
}
