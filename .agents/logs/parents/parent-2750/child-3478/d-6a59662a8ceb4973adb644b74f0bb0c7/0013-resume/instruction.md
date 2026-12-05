## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T132757Z_32abc4140651_m5-3478-thinking-tool-b4",
      "name": "m5-3478-thinking-tool-b4",
      "state": "failed",
      "exit_code": 255,
      "duration_seconds": 3277.429,
      "log": "[local path]",
      "log_excerpt": "check-profiler.py: OK\ncheck-profiler.json: OK\nfree-selection.json: OK\n3546 RUN self\n3187 PSUSP other\n3273 PSUSP other\nNVIDIA A100 80GB PCIe, 79915 MiB, 81920 MiB, 100 %\n{\"run_id\": \"20261204T132758Z-1d06\", \"lsf_job_id\": \"3549\", \"drive_record\": \"operations/meiji-ia/event-vlm-3478/20261204T132758Z-1d06\", \"record_synced_at\": \"2026-12-04T13:29:24Z\"}\nJob <3549> is being resumed\nJOBID STAT QUEUE JOB_NAME\n3549 PSUSP gpu tl-20261204T132758Z-1d06\nTimeout, server isc-iasrv.isc.meiji.ac.jp not responding."
    }
  ]
}
