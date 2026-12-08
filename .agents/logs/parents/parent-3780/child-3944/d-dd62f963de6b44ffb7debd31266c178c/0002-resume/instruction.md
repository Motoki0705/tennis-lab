## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T064905Z_cf2281ca6204_i3944-verified",
      "name": "i3944-verified",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 994.079,
      "log": "[local path]",
      "log_excerpt": "Match build 0, comparison 0\n{\n  \"head\": \"e909f967b7c91432967c913063dc7a52c3c801b0\",\n  \"match\": 0,\n  \"compare\": 0,\n  \"statistics_cli\": 0,\n  \"pytest\": 1,\n  \"frontend\": 0,\n  \"site\": 0,\n  \"prepush\": 0\n}"
    }
  ]
}
