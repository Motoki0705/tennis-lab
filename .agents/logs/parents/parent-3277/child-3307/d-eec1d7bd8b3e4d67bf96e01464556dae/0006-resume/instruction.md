## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T014523Z_6b4862ba4f0f_i3307-review-prepush",
      "name": "i3307-review-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 315.17,
      "log": "[local path]",
      "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 60%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 62%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 70%]\n.....................                                                    [ 77%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 78%]\ntests/e2e/development/test_license_documents.py ........................ [ 86%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 292 passed in 309.32s (0:05:09) ========================\nPre-push pytest exited 0 in 314.98s"
    },
    {
      "job_id": "20261203T014528Z_5b9e5c86bc62_i3307-review-v6",
      "name": "i3307-review-v6",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 746.126,
      "log": "[local path]",
      "log_excerpt": "score video_000/clip_032\nscore video_000/clip_033\nscore video_000/clip_045\nscore video_000/clip_047\nscore video_000/clip_063\n\nreal\t0m24.641s\nuser\t0m9.732s\nsys\t0m3.958s\nIdentical checkout replays: all 11 metric differences and their intervals are exactly zero.\nAll 11 independently replayed clips pass publication equivalence with exactly zero paired differences at ec9995b60205a6873e7ae59da1ca99a71e36bf03\n \"heading_max_deg\": 0.07359699585417988, \"heading_p95_deg\": 2.0490567510038253e-05, \"heading_valid_differences\": 0, \"mesh_valid_differences\": 0, \"physical_heading_availability_differences\": 0, \"position_exact_rows\": 34082, \"position_max_m\": 7.718101860063817e-05, \"position_p95_m\": 1.1920928955078125e-07, \"root_reason_differences\": 0, \"root_valid_differences\": 0, \"yaw_max_deg\": 0.07359699585417988}"
    }
  ]
}
