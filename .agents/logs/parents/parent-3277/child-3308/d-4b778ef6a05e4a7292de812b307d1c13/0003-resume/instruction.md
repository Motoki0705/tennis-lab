## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T071200Z_f2300599ef54_e014-preflight-v2",
      "name": "e014-preflight-v2",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 89.081,
      "log": "[local path]",
      "log_excerpt": "clip_023 cam0: 17 distinct native frames\nclip_023 cam1: 17 distinct native frames\nclip_023 cam2: 17 distinct native frames\nclip_023 cam3: 17 distinct native frames\nclip_029 cam0: 29 distinct native frames\nclip_029 cam1: 29 distinct native frames\nclip_029 cam2: 29 distinct native frames\nclip_029 cam3: 29 distinct native frames\nclip_063 cam0: 19 distinct native frames\nclip_063 cam1: 19 distinct native frames\nclip_063 cam2: 19 distinct native frames\nclip_063 cam3: 19 distinct native frames"
    }
  ]
}
