## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T032437Z_3baac9612e32_e014-no-contact-gate",
      "name": "e014-no-contact-gate",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 897.888,
      "log": "[local path]",
      "log_excerpt": "Train trial no-contact-gate-main at d089e03916161aa6180b267b297486d752a52d5d\nTrain-only output verified\nTrain-only service guard receipts verified for 28 conditions\nd764d67c2c517b753ed2d772dcc1e6c495382e1123b8e14e5c0c14db1b073947  [local path] trial no-contact-gate-stress at d089e03916161aa6180b267b297486d752a52d5d\nTrain-only output verified\nTrain-only service guard receipts verified for 22 conditions\n2878a71b137abbc612a197882f6cf39096c5dbe1520cc60771fda1bda70c7022  [local path]"
    },
    {
      "job_id": "20261205T032437Z_69b7621273f1_e014-rebound-proof",
      "name": "e014-rebound-proof",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 898.642,
      "log": "[local path]",
      "log_excerpt": "Train trial rebound-proof-main at d089e03916161aa6180b267b297486d752a52d5d\nTrain-only output verified\nTrain-only service guard receipts verified for 28 conditions\nbd1b3ce6af551c16482fd118c4b6d9aded90b7711a43e0152cce055fccd5288e  [local path] trial rebound-proof-stress at d089e03916161aa6180b267b297486d752a52d5d\nTrain-only output verified\nTrain-only service guard receipts verified for 22 conditions\nfab35a884992cb48d092ba02af361bdd5c984fc620d2b797cac5175dffe60fc1  [local path]"
    }
  ]
}
