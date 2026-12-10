## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261210T081107Z_b5eb1cd22da9_issue-4182-four-source-videos",
      "name": "issue-4182-four-source-videos",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 209.62,
      "log": "[local path]",
      "log_excerpt": "clip_000/cam1: 356 frames, 1146695 bytes\nclip_000/cam2: 356 frames, 1484408 bytes\nclip_000/cam3: 356 frames, 1477182 bytes\nclip_001/cam0: 561 frames, 2757810 bytes\nclip_001/cam1: 561 frames, 2064692 bytes\nclip_001/cam2: 561 frames, 2640916 bytes\nclip_001/cam3: 561 frames, 2770140 bytes\nclip_002/cam0: 1516 frames, 6306253 bytes\nclip_002/cam1: 1516 frames, 4776254 bytes\nclip_002/cam2: 1516 frames, 6440884 bytes\nclip_002/cam3: 1516 frames, 6322529 bytes\noutputs/issue-4182/four-source-49fca1d8c/comparison.json"
    }
  ]
}
