## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T202459Z_1eae228387cc_issue-4033-direct-geometry-verification",
      "name": "issue-4033-direct-geometry-verification",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 442.775,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 87%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 272 passed in 213.75s (0:03:33) ========================\nPre-push pytest exited 0 in 217.74s\n37799223\", \"prepared_seconds\": 0.49260046100243926, \"seconds\": 1.976195999988704, \"selected_court_frames\": [356, 356, 356, 356], \"selected_ids\": [0, 1, 3, 6], \"selected_reprojection_px\": {\"max\": 23.96057891845703, \"observations\": 91616, \"p50\": 1.592536449432373, \"p95\": 7.11600923538208}, \"shared_court_camera_status\": {\"cam0\": \"accepted\", \"cam1\": \"accepted\", \"cam2\": \"accepted\", \"cam3\": \"accepted\"}}\n585\", \"prepared_seconds\": 0.47929927699442487, \"seconds\": 1.9907834780024132, \"selected_court_frames\": [561, 561, 516, 543], \"selected_ids\": [0, 1, 3, 7], \"selected_reprojection_px\": {\"max\": 23.991586685180664, \"observations\": 150619, \"p50\": 1.8131405115127563, \"p95\": 8.040865898132324}, \"shared_court_camera_status\": {\"cam0\": \"accepted\", \"cam1\": \"accepted\", \"cam2\": \"accepted\", \"cam3\": \"accepted\"}}\na45e2\", \"prepared_seconds\": 0.7522190449963091, \"seconds\": 2.446203526997124, \"selected_court_frames\": [1516, 1516, 1516, 1439], \"selected_ids\": [0, 1, 2, 6], \"selected_reprojection_px\": {\"max\": 23.99885368347168, \"observations\": 402490, \"p50\": 1.736438512802124, \"p95\": 8.5897798538208}, \"shared_court_camera_status\": {\"cam0\": \"accepted\", \"cam1\": \"accepted\", \"cam2\": \"accepted\", \"cam3\": \"accepted\"}}\nSaved CPU replay passed on 21e2b5a8b601af27a146942a4248ad8b45ab8dbd in total 443s"
    }
  ]
}
