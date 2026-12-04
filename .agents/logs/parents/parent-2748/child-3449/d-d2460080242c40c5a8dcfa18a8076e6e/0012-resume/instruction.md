## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T190055Z_5c81ae99fc3d_c23-replay-preflight-retry",
      "name": "c23-replay-preflight-retry",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 170.984,
      "log": "[local path]",
      "log_excerpt": " Network tennis-c23-3449-preflight-retry_default Creating \n Network tennis-c23-3449-preflight-retry_default Created \n Volume tennis-c23-3449-preflight-retry_analytics-postgres-data Creating \n Volume tennis-c23-3449-preflight-retry_analytics-postgres-data Created \n Container tennis-c23-3449-preflight-retry-postgres-1 Creating \n Container tennis-c23-3449-preflight-retry-postgres-1 Created \n Container tennis-c23-3449-preflight-retry-postgres-1 Starting \n Container tennis-c23-3449-preflight-retry-postgres-1 Started \n Container tennis-c23-3449-preflight-retry-postgres-1 Waiting \n Container tennis-c23-3449-preflight-retry-postgres-1 Healthy "
    }
  ]
}
