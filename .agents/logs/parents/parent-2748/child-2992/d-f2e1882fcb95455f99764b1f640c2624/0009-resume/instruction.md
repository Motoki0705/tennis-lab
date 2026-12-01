## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261130T185402Z_6361230f3b8a_i2992-review-train-val",
      "name": "i2992-review-train-val",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1236.225,
      "log": "[local path]",
      "log_excerpt": "baseline: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nscore-035: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nscore-020: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\ngate-off: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\npair-30: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nreproj-30: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nreproj-40: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nlinear-3: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nlinear-6: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nrefiner-coordinates: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nrefiner-gap-3: {'references': 106, 'decided': 0, 'correct': 0, 'false_confirmed': 0, 'unverifiable': 0, 'false_confirmed_rate': None}\nSelected None after train/val, 1120.88 CPU wall seconds"
    },
    {
      "job_id": "20261130T185310Z_902110c4ad68_i2992-review-architecture",
      "name": "i2992-review-architecture",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 64.264,
      "log": "[local path]",
      "log_excerpt": "============================= test session starts ==============================\nplatform linux -- Python 3.11.15, pytest-9.1.1, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 48 items\n\ntests/e2e/development/test_architecture_boundaries.py .................. [ 37%]\n..............................                                           [100%]\n\n======================== 48 passed in 62.14s (0:01:02) ========================="
    }
  ]
}
