## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
失敗情報を調べ、自分で直せるか親AIの判断が必要かを決める。
CI失敗のexcerptは上限付きの抜粋。全文はlog_fileのパスから読む。
直せる場合は実装・意味のある検証・pre-commit・commit・pushを行い、その直後にターンを終了する。
CIの待機は呼出側CLIが担当する。workerはpush後にCIを待たない。
親の判断が必要ならoutcomeをneeds_parentにし、parent_requestへ具体的な依頼を書く。
最終報告は次のschemaを満たすJSONオブジェクト1つだけにする。
repairedのparent_requestはnull、needs_parentでは非空文字列を必須にする。
head_shaは報告時の完全な40桁commit。verificationには実施した検証と結果・未実施を記す。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 2941}
報告schemaは {"type": "object", "additionalProperties": false, "required": ["schema_version", "repair_id", "pr", "outcome", "head_sha", "summary", "verification", "parent_request"], "properties": {"schema_version": {"type": "integer", "const": 1}, "repair_id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"}, "pr": {"type": "integer", "minimum": 1}, "outcome": {"enum": ["repaired", "needs_parent"]}, "head_sha": {"type": "string", "pattern": "^[a-f0-9]{40}$", "maxLength": 40}, "summary": {"type": "string", "pattern": "[local path]"}, "verification": {"type": "array", "items": {"type": "string", "pattern": "[local path]"}}, "parent_request": {"type": ["string", "null"], "pattern": "[local path]"}}}

{
  "reason": "ci_failure",
  "head": "fff1e4de3cee8864fb9bd8e679df82478a5c91ce",
  "ci": {
    "status": "failure",
    "head": "fff1e4de3cee8864fb9bd8e679df82478a5c91ce",
    "reasons": [
      "ci_python_failure"
    ],
    "checks": [
      {
        "name": "Python",
        "status": "completed",
        "conclusion": "failure",
        "html_url": "https://github.com/Motoki0705/tennis-lab/actions/runs/46295874630/job/141455033854"
      }
    ]
  },
  "failed_jobs": [
    {
      "id": 141449798442,
      "name": "CPU tests (4)",
      "run_id": 46295874630,
      "attempt": 1,
      "url": "https://github.com/Motoki0705/tennis-lab/actions/runs/46295874630/job/141449798442",
      "failed_steps": [
        "Test",
        "Summarize test measurements"
      ],
      "log_file": "[local path]",
      "log_unavailable_reason": null,
      "log_chars": 302253,
      "failed_tests": [
        "tests/e2e/agents_ops/test_agents_docs.py::test_shared_memory_matches_the_generated_contract"
      ],
      "failed_tests_total": 1,
      "excerpt_kind": "pytest",
      "excerpt_truncated": false,
      "excerpt": "=========================== short test summary info ============================\nFAILED tests/e2e/agents_ops/test_agents_docs.py::test_shared_memory_matches_the_generated_contract - AssertionError: .agents/memory/workflow/broadcast-to-parents-check-targets.md: [entry_schema] need created <= last_verified <= today\n  .agents/memory/SUMMARY.md: [out_of_sync] run shared_memory sync-index\n  .agents/memory/workflow/index.md: [out_of_sync] run shared_memory sync-index\nassert not [Problem(path='.agents/memory/workflow/broadcast-to-parents-check-targets.md', code='entry_schema', message='need crea...-index'), Problem(path='.agents/memory/workflow/index.md', code='out_of_sync', message='run shared_memory sync-index')]\n===== 1 failed, 2428 passed, 10 skipped, 153 warnings in 910.51s (0:15:10) =====\n\n=================================== FAILURES ===================================\n______________ test_shared_memory_matches_the_generated_contract _______________\n[gw0] linux -- Python 3.11.18 [local path]    def test_shared_memory_matches_the_generated_contract() -> None:\n        problems = memory_checks.validate(ROOT)\n>       assert not problems, \"[local path]".join(\n            f\"{problem.path}: [{problem.code}] {problem.message}\" for problem in problems\n        )\nE       AssertionError: .agents/memory/workflow/broadcast-to-parents-check-targets.md: [entry_schema] need created <= last_verified <= today\nE         .agents/memory/SUMMARY.md: [out_of_sync] run shared_memory sync-index\nE         .agents/memory/workflow/index.md: [out_of_sync] run shared_memory sync-index\nE       assert not [Problem(path='.agents/memory/workflow/broadcast-to-parents-check-targets.md', code='entry_schema', message='need crea...-index'), Problem(path='.agents/memory/workflow/index.md', code='out_of_sync', message='run shared_memory sync-index')]\n\ntests/e2e/agents_ops/test_agents_docs.py:347: AssertionError\n- generated xml file: [local path] -"
    },
    {
      "id": 141455033854,
      "name": "Python",
      "run_id": 46295874630,
      "attempt": 1,
      "url": "https://github.com/Motoki0705/tennis-lab/actions/runs/46295874630/job/141455033854",
      "failed_steps": [
        "Verify jobs and complete CPU coverage"
      ],
      "log_file": "[local path]",
      "log_unavailable_reason": null,
      "log_chars": 274311,
      "failed_tests": [],
      "failed_tests_total": 0,
      "excerpt_kind": "error_context",
      "excerpt_truncated": false,
      "excerpt": "      \"size_in_bytes\": 6634027,\n      \"expired\": false\n    },\n    {\n      \"id\": 15324875406,\n      \"name\": \"cpu-test-measurements-46295874630-shard-6\",\n      \"created_at\": \"2026-11-29T18:51:42Z\",\n      \"size_in_bytes\": 6480997,\n      \"expired\": false\n    },\n    {\n      \"id\": 15324327710,\n      \"name\": \"cpu-test-measurements-46295874630-shard-7\",\n      \"created_at\": \"2026-11-29T18:49:04Z\",\n      \"size_in_bytes\": 6472524,\n      \"expired\": false\n    },\n    {\n      \"id\": 15323494168,\n      \"name\": \"cpu-test-measurements-46295874630-shard-8\",\n      \"created_at\": \"2026-11-29T18:45:52Z\",\n      \"size_in_bytes\": 6789684,\n      \"expired\": false\n    },\n    {\n      \"id\": 15324750502,\n      \"name\": \"cpu-test-measurements-46295874630-shard-9\",\n      \"created_at\": \"2026-11-29T18:49:53Z\",\n      \"size_in_bytes\": 6541714,\n      \"expired\": false\n    },\n    {\n      \"id\": 15324496198,\n      \"name\": \"cpu-test-measurements-46295874630-shard-10\",\n      \"created_at\": \"2026-11-29T18:36:23Z\",\n      \"size_in_bytes\": 5156512,\n      \"expired\": false\n    }\n  ]\n}\n##[error]Process completed with exit code 1."
    }
  ],
  "missing_details": null
}