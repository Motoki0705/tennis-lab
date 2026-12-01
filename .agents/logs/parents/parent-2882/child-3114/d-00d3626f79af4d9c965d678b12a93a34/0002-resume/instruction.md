## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T143159Z_8067edc91366_meiji-v6-identity-prepush",
      "name": "meiji-v6-identity-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 218.002,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 280 passed in 213.56s (0:03:33) ========================\nPre-push pytest exited 0 in 217.83s"
    },
    {
      "job_id": "20261201T143200Z_bd8846520cfe_meiji-v6-identity-recheck",
      "name": "meiji-v6-identity-recheck",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 85.576,
      "log": "[local path]",
      "log_excerpt": "\": \"c9cd3a24f20257ed0313d4f2ce26f7af48d46977d4c62a8449ce71a8bd8af113\", \"longest_unknown_observed_interval\": 6, \"observed_frames\": 184562, \"tracking_sha256\": \"3571918d7ed13ddc18dc45c61b371ca35bd46219863d866eaed63a5a16e99a4b\", \"tracks_with_unknown_observations\": 3, \"unknown_observed_frames\": 13, \"unknown_observed_frames_by_reason\": {\"visual_review_inconclusive\": 13}, \"unknown_observed_intervals\": 5}\n{\"gallery_sha256\": \"e90b09e58eacafd46a65b70efeceb64c9a3b5d28e988b2d4896ab97beffda1ba\", \"links_sha256\": \"52afb9b252bc4fa4613e2077b3f1755fce0d58c39d5795fe1e8e2d2c334dc6c2\", \"registry_sha256\": \"02ca608d43d71e8503af268302241c315e601a192fc33b33f0cd91a9345dd3e3\", \"tracking_sha256\": \"3571918d7ed13ddc18dc45c61b371ca35bd46219863d866eaed63a5a16e99a4b\"}\new_identity\": 0, \"unresolved\": 0}, \"unresolved\": {\"accepted\": 2, \"mixed_track\": 0, \"new_identity\": 0, \"unresolved\": 0}}, \"gt_status\": {\"accepted\": 272, \"mixed_track\": 2, \"new_identity\": 0, \"unresolved\": 2}, \"pair_f1\": 1.0, \"pair_fn\": 0, \"pair_fp\": 0, \"pair_precision\": 1.0, \"pair_recall\": 1.0, \"pair_tp\": 9113}, \"comparison_sha256\": \"156f1d7cf54eb552023d5a155a989f737939a64b9be28c8d63f3b6f060c367f0\"}\nAll seven identity documents are byte-identical on ded988c4e570ab8bf980ea01b61ef4ff4cc7f482"
    }
  ]
}
