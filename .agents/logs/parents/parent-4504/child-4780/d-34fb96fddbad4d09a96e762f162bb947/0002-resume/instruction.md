## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261219T143141Z_0929db6d432e_tl4780-match",
      "name": "tl4780-match",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 966.421,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise TypeError(f'Object of type {o.__class__.__name__} '\nTypeError: Object of type datetime is not JSON serializable\nTraceback (most recent call last):\n    assert not failures, failures\nAssertionError: ['audit']"
    },
    {
      "job_id": "20261219T143142Z_93c8432932ac_tl4780-postgres-tests",
      "name": "tl4780-postgres-tests",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 999.815,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise CalledProcessError(self.returncode, self.args, self.stdout,\n'--no-cov', '--tb=short', '-q', '--durations=0', '--durations-min=0', '--junitxml=./outputs/4780/tests-3dced4bc4/pytest.xml', 'tests/unit/tennis_scene/analytics', 'tests/integration/tennis_scene/analytics', 'tests/unit/scripts/tennis_web/test_verify_match.py', 'src/tennis_web/tests')' returned non-zero exit status 1."
    },
    {
      "job_id": "20261219T143142Z_8787990ec739_tl4780-prepush",
      "name": "tl4780-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 499.429,
      "log": "[local path]",
      "log_excerpt": "...............................                                          [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n================= 289 passed, 6 warnings in 489.09s (0:08:09) ==================\nPre-push pytest exited 0 in 499.18s"
    },
    {
      "job_id": "20261219T143143Z_d3ad725a115d_tl4780-type-diff",
      "name": "tl4780-type-diff",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 197.494,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 1 requested > 10 limit, memory_mib: 26624 reserved + 4096 requested > 26741 limit)\nbase 1 106.287 14\ncurrent 1 11.389 14\n{'head': '3dced4bc4040eda6690c1f7d0990b7aa5cf6669b', 'base': 'f94338aaa6bbbde29954d034c96ae331de33adc5', 'baseline': 14, 'current': 14, 'added': {}, 'removed': {}}"
    }
  ]
}
