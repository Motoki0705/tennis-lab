## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261208T062606Z_f52320fcf202_issue3927-match-consumers",
      "name": "issue3927-match-consumers",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 291.784,
      "log": "[local path]",
      "log_excerpt": "Prepared match_001/clip_062 (430 frames)\nPrepared match_001/clip_063 (341 frames)\nPrepared match_001/clip_064 (1252 frames)\nPrepared match_001/clip_065 (355 frames)\nPrepared match_001/clip_066 (613 frames)\nPrepared match_001/clip_067 (543 frames)\nPrepared match_001/clip_068 (462 frames)\n61c1f63fe37834e594a62edd472e3aef9e99835aa88631827350c27e1542c43c  [local path] match_001/clip_000 windows=14\n2/2 match_001/clip_027 windows=8\nf23372290979ee96fc70881869909b722cffa016a78cd4dd2e3fc815e510807a  [local path] preparation, candidate pilot and fixed SFT hashes recorded"
    },
    {
      "job_id": "20261208T062607Z_884825297d36_issue3927-migration-prepush",
      "name": "issue3927-migration-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 284.135,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: unresolved repository imports:\ntests/e2e/development/test_architecture_boundaries.py:2585: AssertionError\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_static_src_import_modules_exist\n================== 1 failed, 295 passed in 277.54s (0:04:37) ==================="
    }
  ]
}
