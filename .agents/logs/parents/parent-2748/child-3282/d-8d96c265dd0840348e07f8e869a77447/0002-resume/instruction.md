## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T002319Z_2d0b08fa04ee_meiji-v6-observations-prepush",
      "name": "meiji-v6-observations-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 597.02,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_architecture_boundaries.py:1403: AssertionError\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nE       AssertionError: assert {'src.submodu...nt:main', ...} == {'src.submodu...nt:main', ...}\ntests/unit/utils/configuration/test_contracts.py:125: AssertionError\nE       AssertionError: ERROR: run-meiji-v6-player-observations: module -- (not tracked at HEAD (untracked or generated file))\ntests/e2e/skills/test_knowledge_repro_paths.py:99: AssertionError\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_library_main_guards_are_absent\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\nFAILED tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities\nFAILED tests/e2e/skills/test_knowledge_repro_paths.py::test_the_repository_bundles_reference_only_reproducible_scripts\n================== 4 failed, 219 passed in 292.22s (0:04:52) ==================="
    }
  ]
}
