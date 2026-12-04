## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T114617Z_fc182a32abbb_eval-3388-production-standard-m123",
      "name": "eval-3388-production-standard-m123",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 4519.777,
      "log": "[local path]",
      "log_excerpt": " \"upstream_pred\": 129, \"web_annotation\": 608}, \"drive\": \"outputs/event_vlm/evaluate/a0/20261203T114618Z-107c\", \"finish_reason_counts\": {\"length\": 0, \"stop\": 848}, \"lsf_job\": \"3479\", \"model\": \"M1\", \"peak_vram_mib\": 20593, \"run_id\": \"20261203T114618Z-107c\", \"status_counts\": {\"invalid_label\": 670, \"no_event\": 0, \"parse_error\": 142, \"resolved\": 36, \"unresolved\": 0}, \"wall_seconds\": 1683.3229717169888}\n11, \"upstream_pred\": 129, \"web_annotation\": 608}, \"drive\": \"outputs/event_vlm/evaluate/a0/20261203T121701Z-aa60\", \"finish_reason_counts\": {\"length\": 0, \"stop\": 848}, \"lsf_job\": \"3480\", \"model\": \"M2\", \"peak_vram_mib\": 80405, \"run_id\": \"20261203T121701Z-aa60\", \"status_counts\": {\"invalid_label\": 0, \"no_event\": 0, \"parse_error\": 848, \"resolved\": 0, \"unresolved\": 0}, \"wall_seconds\": 1236.5828231180203}\n1, \"upstream_pred\": 129, \"web_annotation\": 608}, \"drive\": \"outputs/event_vlm/evaluate/a0/20261203T124027Z-e6e3\", \"finish_reason_counts\": {\"length\": 0, \"stop\": 848}, \"lsf_job\": \"3481\", \"model\": \"M3\", \"peak_vram_mib\": 79853, \"run_id\": \"20261203T124027Z-e6e3\", \"status_counts\": {\"invalid_label\": 573, \"no_event\": 266, \"parse_error\": 0, \"resolved\": 9, \"unresolved\": 0}, \"wall_seconds\": 1101.615683985001}"
    }
  ]
}
