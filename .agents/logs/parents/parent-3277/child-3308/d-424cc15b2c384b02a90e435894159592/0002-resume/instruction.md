## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T061906Z_03db9ba88ace_i3308-e013-validation",
      "name": "i3308-e013-validation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1393.809,
      "log": "[local path]",
      "log_excerpt": "verify baseline video_000/clip_063\nscore video_000/clip_002\nscore video_000/clip_012\nscore video_000/clip_022\nscore video_000/clip_023\nscore video_000/clip_024\nscore video_000/clip_029\nscore video_000/clip_032\nscore video_000/clip_033\nscore video_000/clip_045\nscore video_000/clip_047\nscore video_000/clip_063"
    }
  ]
}
