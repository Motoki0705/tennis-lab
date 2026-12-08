## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T165336Z_c625ef9147d6_court-weather-sun-inputs",
      "name": "court-weather-sun-inputs",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 549.64,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit)\nPublic NHT export, unchanged B00 caches and 491 captured frames verified.\nReal registry, shards and B00 similarity screen verified.\nValidating A0 through the Court training input.\nPublished [local path] SHA-256 a253af5aff4927cc5dabdca095149e8bf7662e4d3136222637333ac89504494b"
    },
    {
      "job_id": "20261201T170115Z_6bcfab60cc75_court-weather-sun-prepush",
      "name": "court-weather-sun-prepush",
      "state": "failed",
      "exit_code": 2,
      "duration_seconds": 83.018,
      "log": "[local path]",
      "log_excerpt": "collected 162 items / 2 errors\n==================================== ERRORS ====================================\n________ ERROR collecting tests/unit/utils/configuration/test_audit.py _________\n    raise ValueError(\nE   ValueError: src.tasks.court_detection.configuration.SyntheticCourtDatasetSubsetSourceConfig.appearance_manifest declares a Python runtime default; defaults must be composition-owned.\n______ ERROR collecting tests/unit/utils/configuration/test_contracts.py _______\n    raise ValueError(\nE   ValueError: src.tasks.court_detection.configuration.SyntheticCourtDatasetSubsetSourceConfig.appearance_manifest declares a Python runtime default; defaults must be composition-owned.\nERROR tests/unit/utils/configuration/test_audit.py - ValueError: src.tasks.co...\nERROR tests/unit/utils/configuration/test_contracts.py - ValueError: src.task...\n!!!!!!!!!!!!!!!!!!! Interrupted: 2 errors during collection !!!!!!!!!!!!!!!!!!!!\n============================== 2 errors in 36.48s =============================="
    }
  ]
}
