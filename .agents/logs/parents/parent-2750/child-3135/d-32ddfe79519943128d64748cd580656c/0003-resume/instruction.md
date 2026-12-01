## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T153442Z_78e68ee7cbc1_i3135-v4-windows",
      "name": "i3135-v4-windows",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3702.889,
      "log": "[local path]",
      "log_excerpt": "    }\n  },\n  \"candidates\": 1347,\n  \"media_files\": 4392\n}\n23985254401\n4536 data/event_vlm/meiji-v4-short-windows-v1/SHA256SUMS\n23991719397\tdata/event_vlm/meiji-v4-short-windows-v1\nf01cd378bdf29a3e438995113c8fb546406f1adca476ba28c24ffe6baad4699f  data/event_vlm/meiji-v4-short-windows-v1/manifest.json\n5277985679c694b8d1b36273ec0b6752b61347da872fe81d3bd6edcfd845d521  data/event_vlm/meiji-v4-short-windows-v1/SHA256SUMS\n632c127b62c0e090e7a8d66d93ac95ceb972764a4b05ae46f859f2b2dfee12be  data/event_vlm/meiji-v4-short-windows-v1/matches.json\n1cccf838f575cd8973d4b8faebfc64d2fc2f28a244fce95b39b4a4eb7d7aa64f  data/event_vlm/meiji-v4-short-windows-v1/context.json"
    },
    {
      "job_id": "20261201T153446Z_6215716c604d_i3135-prepush",
      "name": "i3135-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 267.683,
      "log": "[local path]",
      "log_excerpt": "=================================== FAILURES ===================================\nE       AssertionError: library main guards:\ntests/e2e/development/test_architecture_boundaries.py:1403: AssertionError\nE       AssertionError: assert False\ntests/unit/utils/configuration/test_audit.py:22: AssertionError\nE       AssertionError: assert {'src.submodu...nt:main', ...} == {'src.submodu...nt:main', ...}\ntests/unit/utils/configuration/test_contracts.py:125: AssertionError\nFAILED tests/e2e/development/test_architecture_boundaries.py::test_library_main_guards_are_absent\nFAILED tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\nFAILED tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities\n================== 3 failed, 421 passed in 262.74s (0:04:22) ==================="
    }
  ]
}
