## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T070532Z_82635cc71271_meiji-ia-3093-recovery-completed",
      "name": "meiji-ia-3093-recovery-completed",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1125.125,
      "log": "[local path]",
      "log_excerpt": "ches\": 1105, \"global_step\": 2425}, \"observed_steps_after_checkpoint\": 215, \"artifact_store_errors\": 6, \"move_retries\": 0, \"artifact_error_classes\": [\"local_artifact_root_missing\", \"local_artifact_root_missing\", \"local_artifact_root_missing\", \"local_artifact_root_missing\", \"local_artifact_root_missing\", \"local_artifact_root_missing\"], \"removed_content_purged_at\": \"2026-12-02T07:06:41.633577+00:00\"}"
    }
  ]
}
