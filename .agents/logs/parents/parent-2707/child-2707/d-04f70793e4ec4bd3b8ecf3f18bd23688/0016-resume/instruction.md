## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T115451Z_72439749c5d2_temporal-pt16-analysis",
      "name": "temporal-pt16-analysis",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1097.26,
      "log": "[local path]",
      "log_excerpt": "Replayed taq-pt16-stride1 and verified its three archive hashes\nReplayed taq-pt16-stride2 and verified its three archive hashes\nReplayed taq-pt16-qpn-minus1 and verified its three archive hashes\nReplayed memotr-pt16-stride1 and verified its three archive hashes\nReplayed memotr-pt16-stride2 and verified its three archive hashes\nReplayed memotr-pt16-memory-0 and verified its three archive hashes\nReplayed memotr-pt16-memory-0.04 and verified its three archive hashes\ndae26b5da41c91eff8aa8d2f6c1dcbc54c0c7b0e79baa1d23a943517f0e9f60b  ./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/pt16-analysis-e8ed73318e38/comparison/pt16-evidence.json\ned1424bf61b13b5189270e60e959a39f5edd40008d9ec649e217ae69a259893c  ./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/pt16-analysis-e8ed73318e38/comparison/bootstrap.json\nefc230cc8ebf9c6fc2132acebd8749d456b39e6e97e73ff129d920e8fda7f3b1  ./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/pt16-analysis-e8ed73318e38/comparison/comparison.csv\n8198dac48dc6d4e615137f59d49fb17cdc5bb3018b379519c96bb71a5b591e6f  ./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/pt16-analysis-e8ed73318e38/comparison/pareto.json\n0ab326ecec4e50e7d8dcaf8e87a22d3997922695d2bfe474367338f292f2371b  ./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/pt16-analysis-e8ed73318e38/comparison/paired-speed-recall.png"
    },
    {
      "job_id": "20261202T115451Z_f3a01bd6e5be_temporal-pt16-overlays",
      "name": "temporal-pt16-overlays",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3406.244,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit, memory_mib: 25600 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit, memory_mib: 26624 reserved + 4096 requested > 26741 limit)\nlocal_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit, memory_mib: 24576 reserved + 4096 requested > 26741 limit)\n{\"codec_name\":\"h264\",\"width\":1920,\"height\":1620,\"avg_frame_rate\":\"15000/1001\",\"nb_read_frames\":\"25\"}\n526c333a5b168eec417a488759608870ecaa3717661a4e37b12eb18f3da6fee0  ./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/pt16-analysis-e8ed73318e38/overlay/004-cam3.mp4\nd040ecf5aed0ef7968de32ff7b50470215af515b6f3e0754a6dc989950a379da  ./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/pt16-analysis-e8ed73318e38/overlay/004-cam3.json\n{\"codec_name\":\"h264\",\"width\":1920,\"height\":1620,\"avg_frame_rate\":\"15000/1001\",\"nb_read_frames\":\"25\"}\n197a69a9020dfbb5e41495f75b9cb599f4e1c064fe60ba37655f05ca28476554  ./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/pt16-analysis-e8ed73318e38/overlay/028-cam3.mp4\n99ec7b06b04f563f7fd910eeb7a85a34ca9db1c4b005a18a60b8dc0c6e7d3458  ./outputs/meiji-temporal-detr-detection/production-pt16-6227a0b9a5e9028a3792fa9acfd458b8aa106893/pt16-analysis-e8ed73318e38/overlay/028-cam3.json"
    }
  ]
}
