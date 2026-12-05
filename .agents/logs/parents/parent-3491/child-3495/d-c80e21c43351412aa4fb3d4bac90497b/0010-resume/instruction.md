## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T021953Z_d867f0fd91f3_e012-all",
      "name": "e012-all",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 618.566,
      "log": "[local path]",
      "log_excerpt": "Evaluation HEAD d181425fe286e4f97dfaca7537799ee08d66fa56\n --terminal-mode match_complete --split train --candidate e012-all --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\nTrain-only output verified\n18cf8bdc8f3bb8fdeab0df12184f2c29c2aeee7e9f6a32a9662aeb1c3262c95f  [local path]  [local path]"
    },
    {
      "job_id": "20261205T021953Z_89e1eb919968_e012-contact-timing-only",
      "name": "e012-contact-timing-only",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 675.804,
      "log": "[local path]",
      "log_excerpt": "Evaluation HEAD d181425fe286e4f97dfaca7537799ee08d66fa56\n match_complete --split train --candidate e012-contact-timing-only --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\nTrain-only output verified\nd4b0eec40b86460742b130d7873e1790f6df5daf1759d197ab592bf984349cdd  [local path]  [local path]  \"reference\": \"ca7512f146a2ad9cc4b39144ec9f75b22aa05b20\",\n  \"commit\": \"d181425fe286e4f97dfaca7537799ee08d66fa56\",\n  \"verified_mode_conditions\": 28,\n  \"differences\": {}\n}\n991dedf6c6b819385148a3478cbd30b347e8673d358c72077f3a919b492c4647  [local path]"
    },
    {
      "job_id": "20261205T021953Z_d4b21143c3ba_e012-no-contact-timing",
      "name": "e012-no-contact-timing",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 579.024,
      "log": "[local path]",
      "log_excerpt": "Evaluation HEAD d181425fe286e4f97dfaca7537799ee08d66fa56\nde match_complete --split train --candidate e012-no-contact-timing --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\nTrain-only output verified\nd0ce97e80ee3e1dd89e1a862c5b669b219f84409632b3c3cf8fbb4b1bdf27342  [local path]  [local path]  \"reference\": \"5205bb95b17b3a6e05179e195c45437dad2d33e2\",\n  \"commit\": \"d181425fe286e4f97dfaca7537799ee08d66fa56\",\n  \"verified_mode_conditions\": 28,\n  \"differences\": {}\n}\ne645c804b6879aa3c01f7213c65e30d9a5f831372fee4f749ad1e34d2bf45219  [local path]"
    },
    {
      "job_id": "20261205T021954Z_898d15894487_e012-no-flight-bounds",
      "name": "e012-no-flight-bounds",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 616.041,
      "log": "[local path]",
      "log_excerpt": "Evaluation HEAD d181425fe286e4f97dfaca7537799ee08d66fa56\node match_complete --split train --candidate e012-no-flight-bounds --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\nTrain-only output verified\n84550cff46cf0059a606618aa8b62301977b957984d711d7c9b3d0391ff649b2  [local path]  [local path]"
    },
    {
      "job_id": "20261205T021954Z_8a1952e81ace_e012-no-clip-constraint",
      "name": "e012-no-clip-constraint",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 678.813,
      "log": "[local path]",
      "log_excerpt": "Evaluation HEAD d181425fe286e4f97dfaca7537799ee08d66fa56\ne match_complete --split train --candidate e012-no-clip-constraint --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\nTrain-only output verified\n7c0caa3e64b974f40d116f9d6e0837d2fcb198fac9566002aaa3f7b73300defb  [local path]  [local path]"
    },
    {
      "job_id": "20261205T021954Z_d83a9186209c_e012-no-service-line",
      "name": "e012-no-service-line",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 615.504,
      "log": "[local path]",
      "log_excerpt": "Evaluation HEAD d181425fe286e4f97dfaca7537799ee08d66fa56\nmode match_complete --split train --candidate e012-no-service-line --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\nTrain-only output verified\nbb9098fa9427f9d4ac67cf83eedccae685f2b035e76fcd170384bd5cd7438d85  [local path]  [local path]"
    },
    {
      "job_id": "20261205T021955Z_2c4b700c2207_e012-stress",
      "name": "e012-stress",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 498.726,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit)\nEvaluation HEAD d181425fe286e4f97dfaca7537799ee08d66fa56\nterminal-mode match_complete --split train --candidate e012-stress --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\nTrain-only output verified\n3c4e06c4a902523f7d81f7684e30150aac846982c7a5119588ec241df0e886c9  [local path]"
    }
  ]
}
