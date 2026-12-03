## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T141353Z_4e1e45c3d89c_c21-review-regenerate-audit",
      "name": "c21-review-regenerate-audit",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 869.959,
      "log": "[local path]",
      "log_excerpt": "  \"supported_edges\": 364\n}\n{\n  \"changed_sections\": [],\n  \"expected_stable_sha256\": \"f7a2b8625f668b04018e9b10ac13218e9b70a2a0a1eb24a52f05ccc788ef995f\",\n  \"matches\": true,\n  \"recorded_sha256\": \"f809d6c4aee913c49b8e99c23fc4d8d21f91c68481d0b83d3964f66e71f89476\",\n  \"source_head\": \"9537a2bd305de33c376a87856226ca3510cadcfc\",\n  \"stable_sha256\": \"f7a2b8625f668b04018e9b10ac13218e9b70a2a0a1eb24a52f05ccc788ef995f\",\n  \"test_scoring_runs\": 1,\n  \"wall_seconds\": 27.20270485599758\n}"
    }
  ]
}
