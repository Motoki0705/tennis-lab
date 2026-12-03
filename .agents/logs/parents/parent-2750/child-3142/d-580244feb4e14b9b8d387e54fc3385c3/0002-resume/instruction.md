## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T043655Z_21df7cf1dbbc_i3142-teacher-pilot",
      "name": "i3142-teacher-pilot",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 967.453,
      "log": "[local path]",
      "log_excerpt": "Traceback (most recent call last):\n    raise RuntimeError(\nRuntimeError: blind failed for video_000/clip_009/oracle_gt/e011: Invalid Codex event stream: 2 validation errors for Usage\n    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden\n    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden ([local path])"
    },
    {
      "job_id": "20261202T043818Z_bc633ef839c2_i3142-teacher-prepush",
      "name": "i3142-teacher-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 265.125,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nE       AssertionError: assert {'src.submodu...nt:main', ...} == {'src.submodu...nt:main', ...}\ntests/unit/utils/configuration/test_contracts.py:125: AssertionError\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\nFAILED tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities\n================== 2 failed, 220 passed in 259.19s (0:04:19) ==================="
    }
  ]
}
