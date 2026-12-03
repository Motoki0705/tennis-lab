## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T194113Z_42c7663da142_wide-pilot-prepush-cli",
      "name": "wide-pilot-prepush-cli",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 228.312,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 73%]\n..................                                                       [ 77%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_precommit.py ...                              [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 84%]\n.......                                                                  [ 86%]\ntests/e2e/development/test_readme_layout.py ............................ [ 92%]\n.....                                                                    [ 93%]\ntests/e2e/development/test_ci_test_lanes.py ............................ [100%]\n\n======================= 436 passed in 224.06s (0:03:44) ========================\nPre-push pytest exited 0 in 228.17s"
    },
    {
      "job_id": "20261202T194113Z_158bc68af9ed_wide-pilot-cli-replay",
      "name": "wide-pilot-cli-replay",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 152.654,
      "log": "[local path]",
      "log_excerpt": "128c04a427ba269d2baf0022ec4e815dff8db437\n399999 candidate train tokens; SHA-256 4d995dbfa40b074aa6d52b9ac36dc6767cce42118bcc136a532cf9a08345eeb1\naudit-comparison-draw.json SHA-256 0b8035c12c1290ab7cda6a7f6b5830bfba10583070cb807847ddb2b256dd70e7\nreview plan 3501418bf3834c6c54e051078bb91184204b9c46fcd3d7e7580f6ea14d2708b0: 23 packets, estimate {'input_tokens': 13957620, 'output_tokens': 419100, 'uncached_input_tokens': 2326270}\ndata/tennis_domain_corpus/.private/wide-3275-pilot/pilot-v1/population.json: OK\ndata/tennis_domain_corpus/.private/wide-3275-pilot/pilot-v1/audit-comparison-draw.json: OK\ndata/tennis_domain_corpus/.private/wide-3275-pilot/pilot-v1/review-comparison/review-plan.json: OK\ndata/tennis_domain_corpus/.private/wide-3275-pilot/pilot-v1/review-comparison/review-result.json: OK"
    }
  ]
}
