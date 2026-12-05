## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T024416Z_da5c8db32e05_e012-val-once",
      "name": "e012-val-once",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1049.634,
      "log": "[local path]",
      "log_excerpt": "    \"3_retention\": true,\n    \"4_inclusion_and_path\": true\n  },\n  \"reproduced\": false,\n  \"e008_observations\": 0,\n  \"e008_locally_wrong\": 0,\n  \"e008_confirmed_wrong\": 0\n}\n14462938b29bf833a667f82243c9ae60a84fed844b9288f4fe0ebd6ad36ae0d2  [local path]  [local path]  [local path]  [local path]"
    }
  ]
}
