## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261219T145556Z_3b556f6c8194_tl4780-cli-comparison",
      "name": "tl4780-cli-comparison",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 310.219,
      "log": "[local path]",
      "log_excerpt": "head {'exit': 1, 'seconds': 65.395, 'cases': {'test_statistics_cli_replays_counts_and_retraces_source_frames': {'status': 'passed', 'seconds': '27.624'}, 'test_cli_query_and_scoped_exports_agree_with_the_persisted_rows': {'status': 'failure', 'seconds': '18.752'}}, 'warning_filter': None}\nbase {'exit': 1, 'seconds': 46.659, 'cases': {'test_cli_query_and_scoped_exports_agree_with_the_persisted_rows': {'status': 'failure', 'seconds': '22.007'}}, 'warning_filter': None}\nNo new failures under serial execution. See comparison.json for unfiltered statuses."
    }
  ]
}
