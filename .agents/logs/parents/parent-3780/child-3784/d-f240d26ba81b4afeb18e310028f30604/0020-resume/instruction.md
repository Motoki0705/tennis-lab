## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T051602Z_8b05e811ea6c_scene-store-post-merge-main",
      "name": "scene-store-post-merge-main",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1021.602,
      "log": "[local path]",
      "log_excerpt": "{\"clips\": 69, \"files\": 36599, \"manifest_sha256\": \"da5fda32774e7668c3976230e737b2911572c994a5a331704d1383529cc6bf6d\", \"match_id\": \"match_001\"}\nb146f6c8146f33ac0a9c9fe\", \"standard_api_clips\": 69, \"web_comparison\": {\"control_head\": \"e58e4c47162b631d6cc82d473b1b897a36b57d5e\", \"implementation_diff_files\": 0, \"implementation_diff_paths\": [\"src\", \"scripts\", \"config\", \"configs\", \"pyproject.toml\", \"uv.lock\"], \"reused_candidate_head\": \"2730804f487ee2f7573cdba2ba6d561ad34a36e9\", \"statistics_cells_matching\": 3412, \"table_row_id_sets_matching\": 14}}"
    }
  ]
}
