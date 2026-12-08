## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T003426Z_821d689cca13_i2710-w2-await-rain-sds-diagnosis",
      "name": "i2710-w2-await-rain-sds-diagnosis",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3128.624,
      "log": "[local path]",
      "log_excerpt": "ended(3568): Wait condition satisfied\nsds-diagnostic.jsonl: OK\ngpu-memory.csv: OK\ndiagnosis.json: OK\nrain.pth: OK\n2026/12/05 10:26:35 NOTICE: Google drive root 'tennis_lab/outputs/court_detection/weather-sun-ablation-v1/w2-a100-rain-diagnosis/20261205T003059Z-7811': 0 differences found\n2026/12/05 10:26:35 NOTICE: Google drive root 'tennis_lab/outputs/court_detection/weather-sun-ablation-v1/w2-a100-rain-diagnosis/20261205T003059Z-7811': 5 matching files\nSat Dec  5 10:25:08: Dispatched 1 Task(s) on Host(s) <isc24-iasrv>, Allocated 1\nSat Dec  5 10:26:24: Done successfully. The CPU time used is 38.3 seconds;\n989e9cec0fd4fc13bb22b793f8724e92429841da757d1d6824  gpu-memory.csv\", \"a53b55ce1389f20e69fd3a3e7db10dd82cb3438fd7eee47d0862679a0c8dab92  diagnosis.json\", \"4b660904e510550b04321745e82e1d653e6042b317cfc66ebb2dba7ff677c394  rain.pth\"], \"disk_bytes\": {\"gpu-memory.csv\": 2153, \"sds-diagnostic.jsonl\": 153752, \"diagnosis.json\": 2317, \"rain.pth\": 2338792, \"result.sha256\": 324}, \"native_gpu_peak_mib\": 70723}"
    },
    {
      "job_id": "20261205T003426Z_9ffaad38282a_i2710-w2-fog-final-transfer-and-queue",
      "name": "i2710-w2-fog-final-transfer-and-queue",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3072.72,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit)\nended(3566): Wait condition satisfied\nfog.pth: OK\nsds-updates.jsonl: OK\ngpu-memory.csv: OK\n2026/12/05 10:25:23 NOTICE: Google drive root 'tennis_lab/outputs/court_detection/weather-sun-ablation-v1/w2-a100-production-fog/20261205T001103Z-6e86': 0 differences found\n2026/12/05 10:25:23 NOTICE: Google drive root 'tennis_lab/outputs/court_detection/weather-sun-ablation-v1/w2-a100-production-fog/20261205T001103Z-6e86': 32 matching files\nfog.pth: OK\nsds-updates.jsonl: OK\ngpu-memory.csv: OK\n[history] retaining 12 inconsistent jobs; inspect with list --include-expired (history=inconsistent)\nqueued: 0-8203566060368198106_2026-12-05T01-25-39-631801893Z_834461_i2710-w2-fog-final-calibration.job"
    }
  ]
}
