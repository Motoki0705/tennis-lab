## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T074904Z_35046060309e_issue3927-main-preparation",
      "name": "issue3927-main-preparation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 243.617,
      "log": "[local path]",
      "log_excerpt": "Prepared match_001/clip_060 (313 frames)\nPrepared match_001/clip_061 (487 frames)\nPrepared match_001/clip_062 (430 frames)\nPrepared match_001/clip_063 (341 frames)\nPrepared match_001/clip_064 (1252 frames)\nPrepared match_001/clip_065 (355 frames)\nPrepared match_001/clip_066 (613 frames)\nPrepared match_001/clip_067 (543 frames)\nPrepared match_001/clip_068 (462 frames)\n61c1f63fe37834e594a62edd472e3aef9e99835aa88631827350c27e1542c43c  [local path] 69 prepared archives and 420 array hashes match the record\ninputs.json SHA-256 61c1f63fe37834e594a62edd472e3aef9e99835aa88631827350c27e1542c43c; 120325040 prepared bytes"
    }
  ]
}
