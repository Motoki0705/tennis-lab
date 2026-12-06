## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261206T040002Z_ecb6fd5b9adb_issue-3664-r1-final-v6",
      "name": "issue-3664-r1-final-v6",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 142.089,
      "log": "[local path]",
      "log_excerpt": "    \"net_error\": 8,\ndependent\": 8}, \"candidate_count\": 69, \"denominator\": 8, \"estimated_count\": 8, \"measurement_sum\": null, \"numerator\": 8, \"unknown_count\": 34, \"value\": 1.0, \"version\": \"practical.v1\"}, \"after\": {\"version\": \"practical.v1\", \"value\": 1.0, \"numerator\": 8, \"denominator\": 8, \"candidate_count\": 69, \"unknown_count\": 34, \"estimated_count\": 8, \"by_source\": {\"outcome_dependent\": 8}, \"measurement_sum\": null}}}}\n\": 4.0, \"out_wide\": 2.0, \"out_both\": 0.0, \"double_fault\": 0.0, \"unreturned\": 8.0, \"other\": 1.0}, \"B\": {\"net_error\": 5.0, \"out_long\": 4.0, \"out_wide\": 0.0, \"out_both\": 0.0, \"double_fault\": 0.0, \"unreturned\": 1.0, \"other\": 2.0}}, \"point_endings_v15\": null, \"point_endings_confirmed_count\": null, \"point_endings_confirmed_excluded\": null, \"changed_v15_practical_values\": 0, \"changed_serve_first_in\": {}}"
    },
    {
      "job_id": "20261206T040002Z_5b6eb67fa251_issue-3664-r1-final-python",
      "name": "issue-3664-r1-final-python",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 163.196,
      "log": "[local path]",
      "log_excerpt": "........................................................................ [ 23%]\n........................................................................ [ 31%]\n........................................................................ [ 39%]\n........................................................................ [ 46%]\n........................................................................ [ 54%]\n........................................................................ [ 62%]\n........................................................................ [ 70%]\n........................................................................ [ 78%]\n........................................................................ [ 85%]\n........................................................................ [ 93%]\n.........................................................                [100%]\n================= 921 passed, 9 warnings in 158.24s (0:02:38) =================="
    },
    {
      "job_id": "20261206T035434Z_e71998bf17ba_issue-3664-r1-demo-e2e",
      "name": "issue-3664-r1-demo-e2e",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 363.605,
      "log": "[local path]",
      "log_excerpt": "  ✓   24 [pc] › tests/browser/viz.spec.ts:76:3 › pose part draws in 3D without console errors (2.7s)\n  ✓   53 [sp] › tests/browser/screens.spec.ts:91:3 › list renders without console errors (1.3s)\n  ✓   54 [sp] › tests/browser/screens.spec.ts:91:3 › summary renders without console errors (2.3s)\n  ✓   55 [sp] › tests/browser/screens.spec.ts:91:3 › court renders without console errors (2.3s)\n  ✓   56 [sp] › tests/browser/screens.spec.ts:91:3 › strokes renders without console errors (2.5s)\n  ✓   57 [sp] › tests/browser/screens.spec.ts:91:3 › zones renders without console errors (1.9s)\n  ✓   58 [sp] › tests/browser/screens.spec.ts:91:3 › points renders without console errors (1.8s)\n  ✓   72 [sp] › tests/browser/viz.spec.ts:76:3 › court part draws in 3D without console errors (1.8s)\n  ✓   73 [sp] › tests/browser/viz.spec.ts:76:3 › trajectories part draws in 3D without console errors (2.1s)\n  ✓   74 [sp] › tests/browser/viz.spec.ts:76:3 › serve part draws in 3D without console errors (2.0s)\n  ✓   75 [sp] › tests/browser/viz.spec.ts:76:3 › positions part draws in 3D without console errors (2.2s)\n  ✓   76 [sp] › tests/browser/viz.spec.ts:76:3 › pose part draws in 3D without console errors (1.8s)"
    },
    {
      "job_id": "20261206T040002Z_4427ea729582_issue-3664-r1-final-prepush",
      "name": "issue-3664-r1-final-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 262.112,
      "log": "[local path]",
      "log_excerpt": "run knowledge-reproduction ('knowledge/runs/run-i3449-sequence-error-propagation/assessment_scope.py' matches 'knowledge/runs/**')"
    }
  ]
}
