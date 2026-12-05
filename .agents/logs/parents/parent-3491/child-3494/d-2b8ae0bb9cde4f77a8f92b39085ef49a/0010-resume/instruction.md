## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T175506Z_4b677fc9a9b3_issue3494-baseline-v2",
      "name": "issue3494-baseline-v2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1227.163,
      "log": "[local path]",
      "log_excerpt": "unconstrained peak RSS KiB 1039048 max wall s 12.697\nBoth modes and 14 conditions present; no test result keys or test clip IDs\nRepetition 2\nmatch_complete train {'M1': [30, 47], 'M2': [34, 47], 'M3': [25, 46], 'M3_v1': [25, 41]}\nmatch_complete val {'M1': [5, 11], 'M2': [5, 11], 'M3': [4, 11], 'M3_v1': [4, 11]}\nmatch_complete peak RSS KiB 1038136 max wall s 9.103\nunconstrained train {'M1': [28, 47], 'M2': [34, 47], 'M3': [25, 46], 'M3_v1': [25, 41]}\nunconstrained val {'M1': [5, 11], 'M2': [5, 11], 'M3': [4, 11], 'M3_v1': [4, 11]}\nunconstrained peak RSS KiB 1038396 max wall s 9.034\nBoth modes and 14 conditions present; no test result keys or test clip IDs\ndb4600173dec4ed8d28859928812ffcc5dc0d4ac2bb4ca117ba3fe8d778ba3d1  outputs/evaluation-prep/baseline-906711369f44eda5b7daba2f8cab1c4dfb644f0b/metrics-1.json\ndb4600173dec4ed8d28859928812ffcc5dc0d4ac2bb4ca117ba3fe8d778ba3d1  outputs/evaluation-prep/baseline-906711369f44eda5b7daba2f8cab1c4dfb644f0b/metrics-2.json"
    }
  ]
}
