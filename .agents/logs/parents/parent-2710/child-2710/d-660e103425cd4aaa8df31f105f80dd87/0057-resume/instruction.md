## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T022803Z_d22b455f5887_i2710-gsir-floor-filtered-score-32",
      "name": "i2710-gsir-floor-filtered-score-32",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 39.423,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit)\nadow_boundary_by_stripe\": [true, true], \"incomplete_visibility_by_stripe\": [false, false], \"caster_counts\": {\"traced_endpoints\": 50, \"shadowed\": 25, \"real\": 25, \"false\": 0, \"real_fraction\": 1.0, \"false_fraction\": 0.0, \"classes\": {\"open\": 25, \"tall\": 0, \"perimeter\": 25, \"net_post\": 0, \"self_shadow\": 0, \"floating\": 0}}}]}, \"report\": \"f8578844d1b3da50b6bd4dc3125646271783b9b9c5f6cbc412914e16e1997bd1\"}"
    }
  ]
}
