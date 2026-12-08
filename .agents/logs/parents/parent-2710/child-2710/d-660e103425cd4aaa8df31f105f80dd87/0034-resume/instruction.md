## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T174127Z_f8bdddf82f99_i2710-gsir-saved-render-qa-diagnosis",
      "name": "i2710-gsir-saved-render-qa-diagnosis",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 85.069,
      "log": "[local path]",
      "log_excerpt": "a0 0 0.0\nsh 13 0.7649948008821078\npbr 40 1.1289353281518224\nrelit 73 0.8499963587552498"
    }
  ]
}
