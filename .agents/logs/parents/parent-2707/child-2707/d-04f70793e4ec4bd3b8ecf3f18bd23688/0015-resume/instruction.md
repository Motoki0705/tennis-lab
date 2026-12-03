## parent CLI が確認した待機結果

全jobが終端した。成果物を検証し、指定された記録を更新する。失敗・取消は原因と残件を確認する。再投入した場合は新しいjob IDを宣言する。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "queue",
  "jobs": [
    {
      "job_id": "0-8203805332071338649_2026-12-02T06-57-47-928661350Z_84953_i2707-taq-pt16-stride1-accuracy.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/accuracy/taq-pt16-stride1"
    },
    {
      "job_id": "0-8203805331730106431_2026-12-02T06-57-48-269893568Z_85030_i2707-memotr-pt16-stride1-accuracy.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/accuracy/memotr-pt16-stride1"
    },
    {
      "job_id": "0-8203805331405325910_2026-12-02T06-57-48-594674089Z_85109_i2707-taq-pt16-stride2-accuracy.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/accuracy/taq-pt16-stride2"
    },
    {
      "job_id": "0-8203805331068901943_2026-12-02T06-57-48-931098056Z_85181_i2707-memotr-pt16-stride2-accuracy.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/accuracy/memotr-pt16-stride2"
    },
    {
      "job_id": "0-8203805330721202525_2026-12-02T06-57-49-278797474Z_85257_i2707-taq-pt16-qpn-minus1-accuracy.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/accuracy/taq-pt16-qpn-minus1"
    },
    {
      "job_id": "0-8203805330354387301_2026-12-02T06-57-49-645612698Z_85338_i2707-memotr-pt16-memory-0-accuracy.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/accuracy/memotr-pt16-memory-0"
    },
    {
      "job_id": "0-8203805329975217324_2026-12-02T06-57-50-024782675Z_85435_i2707-memotr-pt16-memory-0.04-accuracy.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/accuracy/memotr-pt16-memory-0.04"
    },
    {
      "job_id": "0-8203805329553673889_2026-12-02T06-57-50-446326110Z_73479_i2707-paired-pt16-speed.job",
      "state": "done",
      "exit_code": null,
      "log": "[local path]",
      "repro": "[local path]",
      "output_dir": "[local path]"
    }
  ]
}
