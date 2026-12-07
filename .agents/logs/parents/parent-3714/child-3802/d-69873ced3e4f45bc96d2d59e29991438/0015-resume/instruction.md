## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T180847Z_7bd23b0cad0c_issue-3802-bracket-record",
      "name": "issue-3802-bracket-record",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 159.677,
      "log": "[local path]",
      "log_excerpt": "      \"fit_time_error_in_frames\": 1.0750427797172566,\n      \"fit_time_error_in_frames\": 0.9385841863064868,\n      \"fit_time_error_in_frames\": 0.1447735076365375,\n      \"fit_time_error_in_frames\": 0.1447735076365375,"
    }
  ]
}
