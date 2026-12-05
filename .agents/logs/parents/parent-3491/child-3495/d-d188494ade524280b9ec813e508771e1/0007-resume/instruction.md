## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T015421Z_9f25c90fef8d_e009-calibrated-eval",
      "name": "e009-calibrated-eval",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 630.565,
      "log": "[local path]",
      "log_excerpt": "data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/manifest.json: OK\n/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2748-issue-3353-primary/match-sequence/input/match-default.json: OK\ndata/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json: OK\nHEAD ca7512f146a2ad9cc4b39144ec9f75b22aa05b20\ninal-mode match_complete --split train --candidate e009-calibrated --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\n060213fe2e4b143d03226e2ed47adad1032f07f7932b97d07b73aba8fb8acf3c  outputs/e009-acceleration/candidate.json\n060213fe2e4b143d03226e2ed47adad1032f07f7932b97d07b73aba8fb8acf3c  outputs/e009-acceleration/candidate.json\n0014f07cd0839d0360c9368abad3535aa8d67ab92c278d8f24654c6c385c2a5e  outputs/e009-acceleration/compare-baseline.json\n042d4bd1d0f3069adffc87cdaa0081ef016bbabc0daa4592ae00124fd0a37784  outputs/e009-acceleration/compare-e009-2g.json"
    },
    {
      "job_id": "20261205T015421Z_a60f976aff8f_e009-calibrated-prepush",
      "name": "e009-calibrated-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 247.069,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 99 items\n\ntests/e2e/development/test_architecture_boundaries.py .................. [ 18%]\n..............................                                           [ 48%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 54%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 77%]\n.....................                                                    [ 98%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [100%]\n\n======================== 99 passed in 242.36s (0:04:02) ========================\nPre-push pytest exited 0 in 246.91s"
    }
  ]
}
