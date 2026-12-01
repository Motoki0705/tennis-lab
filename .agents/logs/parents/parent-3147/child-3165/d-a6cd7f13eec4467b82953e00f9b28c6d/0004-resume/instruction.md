## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T164742Z_33a884ce60a9_research-session-route-proof",
      "name": "research-session-route-proof",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 269.801,
      "log": "[local path]",
      "log_excerpt": "configfile: pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 1 item\n\ntests/e2e/agents_ops/_research_session_routing_3165.py .                 [100%]\n\n============================= slowest 3 durations ==============================\n48.92s call     tests/e2e/agents_ops/_research_session_routing_3165.py::test_research_route_through_existing_cli\n0.29s setup    tests/e2e/agents_ops/_research_session_routing_3165.py::test_research_route_through_existing_cli\n\n(1 durations < 0.005s hidden.  Use -vv to show these durations.)\n============================== 1 passed in 49.31s =============================="
    },
    {
      "job_id": "20261201T164801Z_ba594df75636_research-session-routing-prepush",
      "name": "research-session-routing-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 169.452,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_ci_test_lanes.py ............................ [ 58%]\n......                                                                   [ 61%]\ntests/integration/github/test_automation_config.py ..................... [ 69%]\n.............                                                            [ 74%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 74%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 87%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================== 255 passed in 78.26s (0:01:18) ========================\nPre-push pytest exited 0 in 81.50s"
    }
  ]
}
