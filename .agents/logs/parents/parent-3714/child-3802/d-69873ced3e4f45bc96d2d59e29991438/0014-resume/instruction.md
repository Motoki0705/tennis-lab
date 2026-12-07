## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T180310Z_9d3e763e7d01_issue-3802-bracket-dev",
      "name": "issue-3802-bracket-dev",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 55.894,
      "log": "[local path]",
      "log_excerpt": "synthetic complete\nsynthetic complete\nseed 3802: baseline {'correct': 23575, 'held': 93063, 'wrong': 2}, candidate {'correct': 32777, 'held': 83858, 'wrong': 5}, promoted {'correct': 9202, 'wrong': 3}"
    },
    {
      "job_id": "20261207T180310Z_21c68253a2bc_issue-3802-bracket-unseen",
      "name": "issue-3802-bracket-unseen",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 56.276,
      "log": "[local path]",
      "log_excerpt": "synthetic complete\nsynthetic complete\nseed 74197: baseline {'correct': 23771, 'held': 92867, 'wrong': 2}, candidate {'correct': 32847, 'held': 83790, 'wrong': 3}, promoted {'correct': 9076, 'wrong': 1}"
    }
  ]
}
