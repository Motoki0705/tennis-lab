## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T013505Z_8b9458a4cdcb_e009-primary",
      "name": "e009-primary",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 666.773,
      "log": "[local path]",
      "log_excerpt": "data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/manifest.json: OK\n/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2748-issue-3353-primary/match-sequence/input/match-default.json: OK\ndata/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json: OK\nHEAD 2ba5991b8c9d0e5c639f5c32cfd33956243ea4d7\nined --terminal-mode match_complete --split train --candidate e009 --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\na43541bf9462ea68a0981623ad0953b4c0c9b68e85eed3d5e4ba5fd18fdd5cea  outputs/e009/candidate.json\na43541bf9462ea68a0981623ad0953b4c0c9b68e85eed3d5e4ba5fd18fdd5cea  outputs/e009/candidate.json\n0014f07cd0839d0360c9368abad3535aa8d67ab92c278d8f24654c6c385c2a5e  outputs/e009/compare.json"
    },
    {
      "job_id": "20261205T013506Z_abf3ea427c32_e009-stress",
      "name": "e009-stress",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 330.657,
      "log": "[local path]",
      "log_excerpt": "713a070ca6aa813ce0320cb2bfd507de3bd38dc7b5fdbcf2aa4a49e116c18d26  outputs/e009/stress.json"
    },
    {
      "job_id": "20261205T013506Z_3fb1146725a1_e009-prepush",
      "name": "e009-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 271.377,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 99 items\n\ntests/e2e/development/test_architecture_boundaries.py .................. [ 18%]\n..............................                                           [ 48%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 54%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 77%]\n.....................                                                    [ 98%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [100%]\n\n======================== 99 passed in 265.89s (0:04:25) ========================\nPre-push pytest exited 0 in 271.17s"
    }
  ]
}
