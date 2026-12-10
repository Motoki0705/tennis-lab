## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261210T160711Z_eba7d6e3784c_i4181-sol62-network-inline-27cf2743b",
      "name": "i4181-sol62-network-inline-27cf2743b",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 26.401,
      "log": "[local path]",
      "log_excerpt": "\"effort\": \"max\", \"exit_code\": 0, \"failure\": null, \"head\": \"27cf2743b41c459dfe6221eeb2c338d68179a11f\", \"log_sha256\": \"7bec23f94c4abeaf9d6ce93baa37a7dff0b3b2128485ade4f98c143593b9ae45\", \"model\": \"gpt-6.2-sol\", \"seconds\": 20.245, \"usage\": {\"cache_write_input_tokens\": 0, \"cached_input_tokens\": 0, \"input_tokens\": 23688, \"output_tokens\": 442, \"reasoning_output_tokens\": 105}, \"wrote_expected_file\": true}"
    }
  ]
}
