## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T035717Z_e1e62fc7c665_m5-3478-lsf-prerequisites",
      "name": "m5-3478-lsf-prerequisites",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2016.842,
      "log": "[local path]",
      "log_excerpt": "exit(3500) || (ended(3500) && ended(3501) && ended(3503)): Wait condition satisfied\n{\"repo\": \"Qwen/Qwen4-35B-A3B\", \"revision\": \"c06f0c19d9411aba77f8d5948f69ae825c7161cb\", \"lsf_job_id\": \"3500\", \"weight_shards\": 33, \"lfs_files\": 35, \"weight_bytes\": 113646722552, \"manifest_sha256\": \"e0de0d62eb7dd9f486b30060b37711b1f712d10daec0a37ae36265f382538647\", \"finished_at\": \"2026-12-04T04:14:06.115025+00:00\", \"elapsed_seconds\": 2739.94}\nJOBID STAT JOB_NAME\n3500 DONE m5-3478-weights\n3501 DONE tl-20261204T032149Z-8e76\n3503 RUN tl-20261204T033956Z-27fe"
    }
  ]
}
