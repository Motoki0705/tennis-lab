## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261212T161330Z_2bb7980623f4_i4501-ci-compare",
      "name": "i4501-ci-compare",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1418.129,
      "log": "[local path]",
      "log_excerpt": "pr 48995986749 a6f9c482921921bbc69572f9f61202531db26d33 failure\nmain 48995989658 f884984592c80e0f4f60ca80e48ba57ebc4f845d failure\npr 217 {'ERROR': 34, 'FAILED': 183}\nan', 'success'), ('Lint', 'success'), ('System dependency tests', 'failure'), ('CPU tests (7)', 'failure'), ('CPU tests (4)', 'failure'), ('CPU tests (8)', 'failure'), ('CPU tests (6)', 'failure'), ('CPU tests (5)', 'failure'), ('CPU tests (2)', 'failure'), ('CPU tests (3)', 'failure'), ('CPU tests (1)', 'failure'), ('CPU tests (0)', 'failure'), ('CPU tests (9)', 'failure'), ('Python', 'failure')]\nTest jobs 12 failed with no pytest entries []\nmain 217 {'ERROR': 34, 'FAILED': 183}\nlure'), ('CPU lane plan', 'success'), ('System dependency tests', 'failure'), ('CPU tests (7)', 'failure'), ('CPU tests (0)', 'failure'), ('CPU tests (6)', 'failure'), ('CPU tests (9)', 'failure'), ('CPU tests (4)', 'failure'), ('CPU tests (5)', 'failure'), ('CPU tests (2)', 'failure'), ('CPU tests (1)', 'failure'), ('CPU tests (3)', 'failure'), ('CPU tests (8)', 'failure'), ('Python', 'failure')]\nTest jobs 12 failed with no pytest entries []\nsummary_changed 1 ['FAILED tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[single]']"
    }
  ]
}
