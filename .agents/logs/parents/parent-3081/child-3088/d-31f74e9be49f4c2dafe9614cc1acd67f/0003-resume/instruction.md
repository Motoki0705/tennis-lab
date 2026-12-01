## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T082229Z_0fdc86a79427_drive3088-wsl-data",
      "name": "drive3088-wsl-data",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1987.282,
      "log": "[local path]",
      "log_excerpt": null
    },
    {
      "job_id": "20261201T082431Z_6e30a29907e0_drive3088-wsl-standard",
      "name": "drive3088-wsl-standard",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 2418.821,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 8 reserved + 4 requested > 10 limit, memory_mib: 18432 reserved + 9216 requested > 26741 limit)"
    }
  ]
}
