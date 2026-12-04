## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T204607Z_8559f18bc23d_c23-development-assessment",
      "name": "c23-development-assessment",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1294.961,
      "log": "[local path]",
      "log_excerpt": "Reading persisted scopes for E4-3-s42\nScored E4-3-s42 in 6.97s\nReading persisted scopes for E4-3-s43\nScored E4-3-s43 in 6.54s\nReading persisted scopes for E4-3-s44\nScored E4-3-s44 in 8.82s\nReading persisted scopes for E4-5-s42\nScored E4-5-s42 in 11.25s\nReading persisted scopes for E4-5-s43\nScored E4-5-s43 in 20.60s\nReading persisted scopes for E4-5-s44\nScored E4-5-s44 in 12.50s"
    }
  ]
}
