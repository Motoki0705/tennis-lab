## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T155802Z_d9d0fc9ad259_i3391-review-c20-inference-resume",
      "name": "i3391-review-c20-inference-resume",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 5712.442,
      "log": "[local path]",
      "log_excerpt": "Comparing merge_gap_control-1-42\n, \"frozen_sha256\": \"0a3d17823c31e0548c0d0877851083c0cca995f31260f3f08ca4597ecae69c1b\", \"repaired_execution\": {\"arcs\": 4681480, \"cpu_seconds\": 22.526104118, \"peak_rss_kib\": 1511376, \"phase\": \"prediction_digest\", \"states\": 50336, \"wall_seconds\": 22.55368422801257}, \"repaired_sha256\": \"0a3d17823c31e0548c0d0877851083c0cca995f31260f3f08ca4597ecae69c1b\", \"reused_frozen\": false, \"reused_repaired\": false}\nComparing merge_gap_control-1-43\nzen_sha256\": \"3b2ca38f6f855a2787bb0429ec26d65ce0b05510254ba285f8d45953252e79c4\", \"repaired_execution\": {\"arcs\": 4695720, \"cpu_seconds\": 22.746193658000003, \"peak_rss_kib\": 1513800, \"phase\": \"prediction_digest\", \"states\": 50952, \"wall_seconds\": 22.77313415397657}, \"repaired_sha256\": \"3b2ca38f6f855a2787bb0429ec26d65ce0b05510254ba285f8d45953252e79c4\", \"reused_frozen\": false, \"reused_repaired\": false}\nComparing merge_gap_control-1-44\nen_sha256\": \"7ba4ab19f9c1a64755ea0cc6cc3fe64710c03ff6e593126346e28b6a6b16091f\", \"repaired_execution\": {\"arcs\": 4698808, \"cpu_seconds\": 22.951780198999998, \"peak_rss_kib\": 1513732, \"phase\": \"prediction_digest\", \"states\": 50416, \"wall_seconds\": 22.975419175985735}, \"repaired_sha256\": \"7ba4ab19f9c1a64755ea0cc6cc3fe64710c03ff6e593126346e28b6a6b16091f\", \"reused_frozen\": false, \"reused_repaired\": false}\nComparing merge_gap_control-2-42\n, \"frozen_sha256\": \"bfe1c4320aee5fb3a12de96c764c9384681d1ca8cb41c75ec2c92812bafc46c8\", \"repaired_execution\": {\"arcs\": 4741216, \"cpu_seconds\": 22.756504553, \"peak_rss_kib\": 1519292, \"phase\": \"prediction_digest\", \"states\": 50520, \"wall_seconds\": 22.78488081099931}, \"repaired_sha256\": \"bfe1c4320aee5fb3a12de96c764c9384681d1ca8cb41c75ec2c92812bafc46c8\", \"reused_frozen\": false, \"reused_repaired\": false}\nComparing merge_gap_control-2-43\nzen_sha256\": \"260627f9903f1fd2933f5656b1c9caeb979fedf4e56207a40f92c7e8ef8457fd\", \"repaired_execution\": {\"arcs\": 4780952, \"cpu_seconds\": 22.794693905000003, \"peak_rss_kib\": 1525516, \"phase\": \"prediction_digest\", \"states\": 51432, \"wall_seconds\": 22.82176464999793}, \"repaired_sha256\": \"260627f9903f1fd2933f5656b1c9caeb979fedf4e56207a40f92c7e8ef8457fd\", \"reused_frozen\": false, \"reused_repaired\": false}\nComparing merge_gap_control-2-44\n, \"frozen_sha256\": \"05980e73de8bd3ac5f805798c5a1088d67cb4af68ce519be53c7a54331dc3204\", \"repaired_execution\": {\"arcs\": 4698808, \"cpu_seconds\": 23.940586564, \"peak_rss_kib\": 1513276, \"phase\": \"prediction_digest\", \"states\": 50416, \"wall_seconds\": 23.96973927100771}, \"repaired_sha256\": \"05980e73de8bd3ac5f805798c5a1088d67cb4af68ce519be53c7a54331dc3204\", \"reused_frozen\": false, \"reused_repaired\": false}"
    }
  ]
}
