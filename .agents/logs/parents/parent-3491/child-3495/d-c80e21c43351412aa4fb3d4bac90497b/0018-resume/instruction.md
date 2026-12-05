## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T041456Z_efb89a1c6865_e012-final-test-once",
      "name": "e012-final-test-once",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1045.506,
      "log": "[local path]",
      "log_excerpt": "Registered test panel baseline at 8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676\nca4af7f9221f2aabdb59fdb9f6639f2bf993d9b447ca520ddbd070cc5cf4241b  [local path] test panel candidate at d181425fe286e4f97dfaca7537799ee08d66fa56\n57a0a0e77c6dfca7c5e1a3952041476d67519feba2339702057f6f0edf986f7d  [local path]  baseline-preregistration.json\nb4f74310a0158216bcc0a75dbc0c0e18692af1c32e5d0443f186fbab69c05e76  candidate-preregistration.json\nca4af7f9221f2aabdb59fdb9f6639f2bf993d9b447ca520ddbd070cc5cf4241b  baseline.json\n57a0a0e77c6dfca7c5e1a3952041476d67519feba2339702057f6f0edf986f7d  candidate.json\n718532ddfd51cec5264899022f6b8fb51a2a762a11611b50ec559dd368d4f270  compare.json"
    }
  ]
}
