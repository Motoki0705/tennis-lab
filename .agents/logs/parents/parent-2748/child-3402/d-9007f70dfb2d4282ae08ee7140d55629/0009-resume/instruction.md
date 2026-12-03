## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T121526Z_e53b1a4c3d88_c22-confirmation-replay",
      "name": "c22-confirmation-replay",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1522.767,
      "log": "[local path]",
      "log_excerpt": "E4-1-s42 completed both boundaries\nE4-1-s43 start, remaining wall and DB recorded\nE4-1-s43 completed both boundaries\nE4-1-s44 start, remaining wall and DB recorded\nE4-1-s44 completed both boundaries\nE4-2-s42 start, remaining wall and DB recorded\nE4-2-s42 completed both boundaries\nE4-2-s43 start, remaining wall and DB recorded\nE4-2-s43 completed both boundaries\nE4-2-s44 start, remaining wall and DB recorded\nE4-2-s44 completed both boundaries\nC22 confirmation replay complete: 48 conditions, 96 boundaries"
    }
  ]
}
