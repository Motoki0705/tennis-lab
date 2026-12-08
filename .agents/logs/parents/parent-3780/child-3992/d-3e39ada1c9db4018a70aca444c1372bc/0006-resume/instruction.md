## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T104511Z_e9da24d255ad_i3992-active-generation-stage",
      "name": "i3992-active-generation-stage",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1852.147,
      "log": "[local path]",
      "log_excerpt": "{\"retirements\": 2484, \"write_bytes_upper_bound\": 189531891}\ntory_files\": 39089, \"paths_removed\": 2484, \"removed_by_suffix\": {\".json\": 138, \".npy\": 2208, \".npz\": 69, \".yaml\": 69}, \"removed_paths_reused_by_inode\": 2277, \"result_inventory_files\": 36605, \"runtime_locks_excluded\": 69, \"runtime_locks_in_candidate\": 0, \"runtime_locks_in_plan\": 0, \"source_paths_rechecked\": 2694, \"write_bytes_upper_bound\": 189531891}, \"seconds\": 1820.271, \"standard_clip_reads\": 69}"
    }
  ]
}
