## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261220T062739Z_95d5ae96d8cb_tl4839-accept-68a291e6b",
      "name": "tl4839-accept-68a291e6b",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 369.439,
      "log": "[local path]",
      "log_excerpt": "strict 9b3ba532b4594d5b745f8c012f309cbf1bdcdeaa402dae05b3ab258fef72b0b4 True\nstrict all fields except generation match 3412\nprotected 69 score and identity, 26 endings, 10 unknowns, 3 roles all equal\nends {2: 19, 7: 90, 10: 128, 12: 164, 20: 275, 25: 351, 31: 452, 34: 471, 36: 535, 40: 575, 42: 601, 53: 739, 63: 857, 68: 904}\ngroup sizes Counter({'none': 2860, 'p36': 150, 'low': 118, 'serve': 84, 'role': 77, 'position': 36, 'out': 30, 'loss': 28, 'missing': 15, 'p7': 14})\nchanged 117 Counter({'position': 36, 'out': 30, 'loss': 28, 'serve': 23})\npreserved groups and original unheld cells 3295\nunheld by group Counter({'position': 36, 'out': 30, 'serve': 12})\nstatus Counter({('partial', 'complete'): 66, ('partial', 'partial'): 31, ('unavailable', 'unavailable'): 16, ('unavailable', 'complete'): 4})\nscalar changes Counter({'position': 35})\npractical changes Counter({'position': 35, 'out': 24, 'serve': 6})\ndedicated DB cleanup checked"
    },
    {
      "job_id": "20261220T062739Z_0fb2e8a609fe_tl4839-tests-68a291e6b",
      "name": "tl4839-tests-68a291e6b",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 323.363,
      "log": "[local path]",
      "log_excerpt": "ℹ fail 0"
    }
  ]
}
