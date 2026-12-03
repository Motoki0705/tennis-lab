## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T182632Z_d66e540fa122_i3450-recorder-requalify",
      "name": "i3450-recorder-requalify",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 377.19,
      "log": "[local path]",
      "log_excerpt": "5535811031aebf818359fa45261f75659ae\", \"execution_key\": \"cc2a43d082841186c0399cdc6d9355f5fc7d37bf18a66d2fc8ac585bf12b1582\", \"path\": \"components/player_triangulation/5a4a0e8454c0965885b4b9d19a8ad5535811031aebf818359fa45261f75659ae/player_triangulation.json\", \"schema\": \"player_skeletons\", \"sha256\": \"4483a548a54d327df2a97bca8dea14e054c7b232607d41451bc5429408c38645\", \"version\": 1}, \"status\": \"cached\"}}"
    }
  ]
}
