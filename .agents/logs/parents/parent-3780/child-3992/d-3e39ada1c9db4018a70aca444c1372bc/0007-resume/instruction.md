## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T111712Z_c6d129260937_i3992-active-web",
      "name": "i3992-active-web",
      "state": "failed",
      "exit_code": 124,
      "duration_seconds": 48.063,
      "log": "[local path]",
      "log_excerpt": null
    },
    {
      "job_id": "20261208T111712Z_b7b927380526_i3992-active-preparation",
      "name": "i3992-active-preparation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 238.811,
      "log": "[local path]",
      "log_excerpt": "Prepared match_001/clip_059 (475 frames)\nPrepared match_001/clip_060 (313 frames)\nPrepared match_001/clip_061 (487 frames)\nPrepared match_001/clip_062 (430 frames)\nPrepared match_001/clip_063 (341 frames)\nPrepared match_001/clip_064 (1252 frames)\nPrepared match_001/clip_065 (355 frames)\nPrepared match_001/clip_066 (613 frames)\nPrepared match_001/clip_067 (543 frames)\nPrepared match_001/clip_068 (462 frames)\n292e1052fd92f665182e01cda8e4c418dc212e38072ba3c1decfd583176ac435  [local path]": \"61c1f63fe37834e594a62edd472e3aef9e99835aa88631827350c27e1542c43c\", \"compared_archives\": 69, \"manifest_sha256\": \"d2814e8bcf0b7918a311b9922df2e884783fad0b1f136127a6615d3ebe948e2d\", \"match_checksums_sha256\": \"e73d4ce5b4ce3f08ea5de0cd0d951f2641c2ce80f343527f0f98ffcff95cd390\", \"prepared_inputs_sha256\": \"292e1052fd92f665182e01cda8e4c418dc212e38072ba3c1decfd583176ac435\", \"seconds\": 229.833}"
    },
    {
      "job_id": "20261208T111712Z_eecb6ea83b7f_i3992-active-dry-run",
      "name": "i3992-active-dry-run",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 174.088,
      "log": "[local path]",
      "log_excerpt": "    },\n    \"add\": {\n      \"before\": 0,\n      \"after\": 29912453165\n    },\n    \"remove\": {\n      \"before\": 29903379290,\n      \"after\": 0\n    }\n  },\n  \"runtime_locks_in_plan\": 0\n}"
    }
  ]
}
