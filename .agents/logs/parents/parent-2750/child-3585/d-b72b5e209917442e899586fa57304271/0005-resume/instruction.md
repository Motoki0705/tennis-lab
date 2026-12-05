## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T123910Z_ded2c4417e35_i3585-verify-reused-assets",
      "name": "i3585-verify-reused-assets",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 103.284,
      "log": "[local path]",
      "log_excerpt": "\nMEMORY USAGE:\nMAX MEM: 569 Mbytes;  AVG MEM: 480 Mbytes; MEM Efficiency: 0.00%\n\nCPU USAGE:\nCPU PEAK: 0.30 ;  CPU PEAK DURATION: 64 second(s)\nCPU AVERAGE EFFICIENCY: 5.47% ;  CPU PEAK EFFICIENCY: 7.42%\n\nSummary of time in seconds spent in various states by  Sat Dec  5 21:40:52\n  PEND     PSUSP    RUN      USUSP    SSUSP    UNKWN    TOTAL\n  1        0        121      0        0        0        122         \n"
    }
  ]
}
