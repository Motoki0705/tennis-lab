## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T053819Z_62f2c59c7e61_e012-validation-diagnosis-and-visual",
      "name": "e012-validation-diagnosis-and-visual",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 117.386,
      "log": "[local path]",
      "log_excerpt": "clip_029 cam0: 4 distinct native frames\nclip_029 cam1: 4 distinct native frames\nclip_029 cam2: 4 distinct native frames\nclip_029 cam3: 4 distinct native frames\nclip_047 cam0: 1 distinct native frames\nclip_047 cam1: 1 distinct native frames\nclip_047 cam2: 1 distinct native frames\nclip_047 cam3: 1 distinct native frames\nclip_063 cam0: 5 distinct native frames\nclip_063 cam1: 5 distinct native frames\nclip_063 cam2: 5 distinct native frames\nclip_063 cam3: 5 distinct native frames"
    }
  ]
}
