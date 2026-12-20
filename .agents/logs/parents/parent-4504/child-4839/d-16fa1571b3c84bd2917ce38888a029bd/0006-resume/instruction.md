## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261220T071855Z_ebf1af1d74c0_tl4839-ci-72343a8c7",
      "name": "tl4839-ci-72343a8c7",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 840.311,
      "log": "[local path]",
      "log_excerpt": "CPU tests (3) failure 156119191211\nCPU tests (4) failure 156119191239\nCPU tests (2) failure 156119191248\nSystem dependency tests failure 156119191251\nCPU tests (1) failure 156119191263\nCPU tests (6) failure 156119191267\nCPU tests (9) failure 156119191294\nCPU tests (7) failure 156119191303\nCPU tests (0) failure 156119191314\nCPU tests (5) failure 156119191363\nCPU tests (8) failure 156119191385\nPython failure 156122608531"
    }
  ]
}
