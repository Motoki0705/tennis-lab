## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T072404Z_6c236a9e023b_i3944-parent-decision",
      "name": "i3944-parent-decision",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 402.914,
      "log": "[local path]",
      "log_excerpt": "Decision follow-up at 6491f4fcf126951168f2eaefd326e3ab7b3f1961\n======================== 3 passed, 4 warnings in 16.42s ========================\nPre-push tests for HEAD 6491f4fcf126951168f2eaefd326e3ab7b3f1961\n======================= 370 passed in 364.77s (0:06:04) ========================\nPre-push pytest exited 0 in 371.09s"
    }
  ]
}
