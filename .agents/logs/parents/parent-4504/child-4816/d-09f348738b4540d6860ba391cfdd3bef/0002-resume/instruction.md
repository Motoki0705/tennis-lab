## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261220T005027Z_53269145a3ee_tl4816-prepush",
      "name": "tl4816-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 91.875,
      "log": "[local path]",
      "log_excerpt": "skip runtime-verification (no matching change)\n============================= test session starts ==============================\nplatform linux -- Python 3.11.15, pytest-9.2.0, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 4 items\n\ntests/e2e/development/test_architecture_boundaries.py ....               [100%]\n\n============================== 4 passed in 57.37s ==============================\nPre-push pytest exited 0 in 60.15s"
    },
    {
      "job_id": "20261220T005220Z_88c03715e3f7_tl4816-reviewed",
      "name": "tl4816-reviewed",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 761.783,
      "log": "[local path]",
      "log_excerpt": "Verifier failed, see ./outputs/4816/tl4816-c13d09ed/strict/verify.err\nVerifier failed, see ./outputs/4816/tl4816-c13d09ed/best/verify.err\nTraceback (most recent call last):\nAssertionError: Inspect the saved acceptance evidence"
    }
  ]
}
