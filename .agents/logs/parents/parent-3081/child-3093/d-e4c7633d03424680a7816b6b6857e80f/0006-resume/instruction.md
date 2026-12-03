## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T065149Z_b4ec102ed188_meiji-ia-3093-drill-remove",
      "name": "meiji-ia-3093-drill-remove",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 683.69,
      "log": "[local path]",
      "log_excerpt": "{\"run_id\": \"20261202T064355Z-f556\", \"observed_epoch_index\": 2, \"observed_batch\": 5}\n8d1\", \"checkpoint_bytes\": 377253163, \"expected_checkpoint_global_step\": 2210, \"progress_before\": {\"epoch_index\": 2, \"batch\": 215, \"epoch_batches\": 1105, \"global_step\": 2425}, \"removal_started_at\": \"2026-12-02T07:01:39.892782+00:00\", \"runs_removed_at\": \"2026-12-02T07:01:39.893336+00:00\", \"data_removed_at\": \"2026-12-02T07:01:39.902371+00:00\", \"scratch_removed_at\": \"2026-12-02T07:01:39.902406+00:00\"}"
    },
    {
      "job_id": "20261202T064153Z_d0c561666cbd_meiji-ia-3093-timeout-artifacts",
      "name": "meiji-ia-3093-timeout-artifacts",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 899.426,
      "log": "[local path]",
      "log_excerpt": "  \"artifact_store_errors\": 2,"
    }
  ]
}
