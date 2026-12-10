## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T230217Z_d9d5362395a9_i3808-v6-main-rules",
      "name": "i3808-v6-main-rules",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 953.131,
      "log": "[local path]",
      "log_excerpt": "sha256=d7c958917596fe62023af5c98e799ff8e97bcf9ad8df0d0fe1c8d6162a811d06\nauto/teacher\nsha256=9e0d70b9854fa0540614256194265697aa4f0cd9dece649a5d548ea1b88667d9\nauto/practical\nsha256=f1a449f5638472a059c82c3c644e0adb481819c0b051909c64ccde66d6b97655\nauto/audit-with-policy\ncomparison_sha256=386282a28bad78282191a502c9c72f11cbcd9dc3bf82959bd736f3c58300ee58\nscenes_sha256=3ffd6b0908328bab80de6048e8910ef6ff4fbabbd7d51d9c7cdc2c3c6e7b603e\nsha256=d553364595265e8cf4f311f01acfb3f9ec0a067b7a4becdf4e4a716cf6071cdd\nauto/statistics\nauto/qa-snapshot\nauto/qa-generation"
    }
  ]
}
