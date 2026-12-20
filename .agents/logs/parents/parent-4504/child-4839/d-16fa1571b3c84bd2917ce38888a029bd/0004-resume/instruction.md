## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261220T064155Z_8d66ad225636_tl4839-ci-68a291e6b",
      "name": "tl4839-ci-68a291e6b",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 642.541,
      "log": "[local path]",
      "log_excerpt": "System dependency tests failure 156108180344\nCPU tests (4) failure 156108180429\nCPU tests (1) failure 156108180439\nCPU tests (7) failure 156108180442\nCPU tests (2) failure 156108180455\nCPU tests (9) failure 156108180466\nCPU tests (6) failure 156108180470\nCPU tests (8) failure 156108180480\nCPU tests (5) failure 156108180491\nCPU tests (0) failure 156108180508\nCPU tests (3) failure 156108180518\nPython failure 156111474658"
    }
  ]
}
