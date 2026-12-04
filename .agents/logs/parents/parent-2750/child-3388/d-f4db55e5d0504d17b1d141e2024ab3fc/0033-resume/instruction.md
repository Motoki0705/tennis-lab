## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T033155Z_a0c0b78e257f_eval-3388-watch-m4-thinking-retry",
      "name": "eval-3388-watch-m4-thinking-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3166.418,
      "log": "[local path]",
      "log_excerpt": ".020972582298086462, \"status_counts\": {\"invalid_label\": 1, \"no_event\": 4, \"parse_error\": 42, \"resolved\": 17, \"truncated\": 0, \"unresolved\": 0}, \"thinking\": {\"max_tokens\": 13314, \"mean_tokens\": 6498.671875, \"median_tokens\": 6388.5, \"p95_tokens\": 11560, \"seconds_per_sample\": 37.97289029187411, \"token_limit_count\": 0, \"token_limit_rate\": 0.0, \"truncated_rate\": 0.0}, \"wall_seconds\": 3051.6032356129726}"
    }
  ]
}
