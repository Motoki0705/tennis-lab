## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T021730Z_ef01d6a08a5e_issue-2788-latest-tree-validation",
      "name": "issue-2788-latest-tree-validation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 247.5,
      "log": "[local path]",
      "log_excerpt": "============================= slowest 10 durations =============================\n78.69s call     tests/unit/utils/configuration/test_discovery.py::test_configuration_modules_import_cold_in_either_order[modules0]\n76.01s call     tests/unit/utils/configuration/test_discovery.py::test_configuration_modules_import_cold_in_either_order[modules1]\n29.37s setup    tests/e2e/development/test_architecture_boundaries.py::test_court_line_preprocessing_size_has_one_public_surface\n28.64s call     tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\n9.47s teardown tests/e2e/development/test_architecture_boundaries.py::test_repository_snapshot_is_fresh_and_detects_mutation\n5.53s call     tests/e2e/development/test_architecture_boundaries.py::test_compatibility_declarations_and_unused_private_forwarders_are_absent\n4.71s call     tests/unit/utils/configuration/test_contracts.py::test_catalog_has_exact_source_declaration_parity\n3.60s call     tests/e2e/development/test_architecture_boundaries.py::test_removed_modules_have_no_forwarding_path_or_owned_reference\n3.35s call     tests/e2e/development/test_architecture_boundaries.py::test_static_src_import_modules_exist\n2.75s call     tests/e2e/development/test_architecture_boundaries.py::test_tennis_scene_configuration_consumers_import_from_domain_modules\n======================= 417 passed in 245.20s (0:04:05) ========================"
    }
  ]
}
