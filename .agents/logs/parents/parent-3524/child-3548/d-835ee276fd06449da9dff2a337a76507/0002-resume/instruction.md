## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T071246Z_0e30c61de35a_i3548-acceptance",
      "name": "i3548-acceptance",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 123.138,
      "log": "[local path]",
      "log_excerpt": "9.18s call     tests/integration/tennis_scene/test_gvhmr_input_from_stored_selection.py::test_standard_body_declarations_with_person_precision_cache_and_publication[fp16-float16]\n9.10s call     tests/integration/tennis_scene/test_gvhmr_input_from_stored_selection.py::test_standard_body_declarations_with_person_precision_cache_and_publication[fp32-float32]\n8.67s call     tests/integration/tennis_scene/analytics/test_statistics_postgres.py::test_statistics_cli_replays_counts_and_retraces_source_frames\n================= 775 passed, 8 warnings in 111.68s (0:01:51) ==================\n Container tennis-lab-i3548-tbfv0b-postgres-1 Stopping \n Container tennis-lab-i3548-tbfv0b-postgres-1 Stopped \n Container tennis-lab-i3548-tbfv0b-postgres-1 Removing \n Container tennis-lab-i3548-tbfv0b-postgres-1 Removed \n Network tennis-lab-i3548-tbfv0b_default Removing \n Volume tennis-lab-i3548-tbfv0b_analytics-postgres-data Removing \n Volume tennis-lab-i3548-tbfv0b_analytics-postgres-data Removed \n Network tennis-lab-i3548-tbfv0b_default Removed "
    },
    {
      "job_id": "20261205T071246Z_4e26e0234082_prepush",
      "name": "prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 268.358,
      "log": "[local path]",
      "log_excerpt": "tests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 297 passed in 263.47s (0:04:23) ========================\nPre-push pytest exited 0 in 268.18s"
    }
  ]
}
