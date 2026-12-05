## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T123155Z_93f07a7f1dd2_i3506-m4-thinking-val848",
      "name": "i3506-m4-thinking-val848",
      "state": "failed",
      "exit_code": 255,
      "duration_seconds": 1342.797,
      "log": "[local path]",
      "log_excerpt": "NVIDIA A100 80GB PCIe, 73583 MiB, 81920 MiB, 0 %\n3544 RUN same-user\n3187 PSUSP other-user\n3273 PSUSP other-user\n{\"run_id\": \"20261204T123158Z-1c20\", \"lsf_job_id\": \"3546\", \"drive_record\": \"operations/meiji-ia/event-vlm-3506/20261204T123158Z-1c20\", \"record_synced_at\": \"2026-12-04T12:47:57Z\"}\nTimeout, server isc-iasrv.isc.meiji.ac.jp not responding.\n{\"network\": {\"dns_resolved\": false, \"tcp_reachable\": false, \"ssh_connected\": false}, \"reason\": \"vpn_unavailable\"}"
    }
  ]
}
