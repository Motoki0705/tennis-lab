## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261207T232026Z_84abc8e4ed1c_scene-store-match-web-and-sequence-regressions",
      "name": "scene-store-match-web-and-sequence-regressions",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 160.417,
      "log": "[local path]",
      "log_excerpt": "configfile: pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 39 items\n\nsrc/tennis_web/tests/test_read_api.py ........                           [ 20%]\nsrc/tennis_web/tests/test_sequence_api.py ....                           [ 30%]\ntests/integration/tennis_scene/analytics/test_sequence_postgres.py ..... [ 43%]\n...............                                                          [ 82%]\ntests/integration/tennis_scene/analytics/test_identity_postgres.py ..... [ 94%]\n..                                                                       [100%]\n\n================== 39 passed, 1 warning in 140.34s (0:02:20) ==================="
    },
    {
      "job_id": "20261207T232205Z_e538cfa699cd_scene-store-current-web-api",
      "name": "scene-store-current-web-api",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 5.784,
      "log": "[local path]",
      "log_excerpt": "Evidence directory build.bQrIyQzp\nBuild exited 1. See build.stderr in the private evidence directory."
    },
    {
      "job_id": "20261207T232331Z_5cdfe5e256ff_scene-store-current-cpu-verification",
      "name": "scene-store-current-cpu-verification",
      "state": "failed",
      "exit_code": 5,
      "duration_seconds": 7.138,
      "log": "[local path]",
      "log_excerpt": "============================= test session starts ==============================\nplatform linux -- Python 3.11.15, pytest-9.2.0, pluggy-1.6.0\nrootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncreated: 2/2 workers\n2 workers [0 items]\n\n\n============================ no tests ran in 4.02s ============================="
    }
  ]
}
