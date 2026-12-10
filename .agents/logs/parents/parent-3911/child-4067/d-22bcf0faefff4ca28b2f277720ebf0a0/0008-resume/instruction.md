## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T162805Z_982b1684aae7_i4067-prepush-publish-render-enabled",
      "name": "i4067-prepush-publish-render-enabled",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 226.368,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 278 passed in 216.72s (0:03:36) ========================\nPre-push pytest exited 0 in 220.79s\nTo github.com:Motoki0705/tennis-lab.git\n   2d70cae3b..f3854a647  f3854a647cdbdb39040327ffe2b38d734de8d752 -> codex/parent-3911-issue-4067-primary\n[history] retaining 12 inconsistent jobs; inspect with list --include-expired (history=inconsistent)\nqueued: 0-8203166089508966008_2026-12-09T16-31-50-491033991Z_2147071_i4067-bf16-m2-base-golden-render-enabled.job\nhttps://github.com/Motoki0705/tennis-lab/pull/4081#issuecomment-7558297514"
    }
  ]
}
