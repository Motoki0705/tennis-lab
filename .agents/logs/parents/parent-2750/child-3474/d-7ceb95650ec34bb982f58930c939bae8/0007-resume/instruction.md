## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T050506Z_9d8d06451897_meiji-3474-nonthinking-64",
      "name": "meiji-3474-nonthinking-64",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 2025.458,
      "log": "[local path]",
      "log_excerpt": "run 20261204T053127Z-d437 failed: worktree_setup_failed"
    }
  ]
}
