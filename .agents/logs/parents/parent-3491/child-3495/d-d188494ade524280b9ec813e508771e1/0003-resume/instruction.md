## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T003220Z_3e8e5a09a25d_e003-primary",
      "name": "e003-primary",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 773.119,
      "log": "[local path]",
      "log_excerpt": "data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v6/manifest.json: OK\n/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2748-issue-3353-primary/match-sequence/input/match-default.json: OK\ndata/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json: OK\nHEAD 716d5a2349d22f1b452936b104f18cbbdee5b36f\nterminal-mode match_complete --split train --candidate e003-delta3 --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654\nb37a92e7d1bcab75e6ba7c0f6bf49bf579ab2a9f2ec81fa20da0282011d17a22  outputs/e003/candidate-delta3.json\nb37a92e7d1bcab75e6ba7c0f6bf49bf579ab2a9f2ec81fa20da0282011d17a22  outputs/e003/candidate-delta3.json\n65bf23c1cf2942e0e1d7e3119063ce5759a3588d7414d15d2fe8785efadc553f  outputs/e003/compare-delta3.json"
    },
    {
      "job_id": "20261205T003221Z_e600dcd90f06_e003-e4",
      "name": "e003-e4",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1290.327,
      "log": "[local path]",
      "log_excerpt": "Completed outputs/e003/e4/exact.json\nCompleted outputs/e003/e4/delta-3.json\n6eb617db6b8f116302c15a173a9f033bd41f92388030e6d633693ecd05198fc9  outputs/e003/e4/delta-3.json\ne8b805125b5dcab1892badfec72db82508de8efb9a69a2995fbfaeae5db8788a  outputs/e003/e4/exact.json"
    },
    {
      "job_id": "20261205T003221Z_ca35148b3edb_e003-sensitivity",
      "name": "e003-sensitivity",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2108.812,
      "log": "[local path]",
      "log_excerpt": "Completed outputs/e003/sensitivity/delta-2.json\nCompleted outputs/e003/sensitivity/delta-4.json\nCompleted outputs/e003/sensitivity/delta-5.json\ncff746b56d50603ae10b08290be8d8b6406951549d68151c7db2802d8a89f020  outputs/e003/sensitivity/delta-2.json\nac79a949e9878aa02fb1a485bed2208af94b957a6c7c27587df67e97a9a3b2b5  outputs/e003/sensitivity/delta-4.json\nf3b9f53d88c2fba1cedeec38f48b340a1e420cb25078327f08e57d6d94a79a2c  outputs/e003/sensitivity/delta-5.json"
    },
    {
      "job_id": "20261205T003237Z_42482a6fa1da_e003-prepush",
      "name": "e003-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 311.939,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 99 items\n\ntests/e2e/development/test_architecture_boundaries.py .................. [ 18%]\n..............................                                           [ 48%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 54%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 77%]\n.....................                                                    [ 98%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [100%]\n\n======================== 99 passed in 306.54s (0:05:06) ========================\nPre-push pytest exited 0 in 311.73s"
    }
  ]
}
