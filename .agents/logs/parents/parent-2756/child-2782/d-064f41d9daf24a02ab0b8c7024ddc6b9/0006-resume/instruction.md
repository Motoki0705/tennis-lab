## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T012628Z_03697db3a0c2_phase1-review-regression",
      "name": "phase1-review-regression",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 360.85,
      "log": "[local path]",
      "log_excerpt": "11.45s call     tests/e2e/tennis_scene/test_video_court_cli.py::test_single_clip_cli_loads_pinned_shared_geometry_or_records_failure[False]\n11.42s call     tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[dataset]"
    },
    {
      "job_id": "20261129T012628Z_f8606b896c5b_phase1-review-frozen-v4",
      "name": "phase1-review-frozen-v4",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 88.655,
      "log": "[local path]",
      "log_excerpt": "24f7a73a94d0\", \"v4_manifest_sha256\": \"8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c\", \"v4_sha256sums_sha256\": \"06a1ba201881cfe8cf873e721adc07d5367c0ae9e3893aaaf0570d098648eaae\"}, \"clip_count\": 69, \"checksum_verification\": {\"files_listed\": 21341, \"files_verified\": 829, \"scope\": \"ingest_files\"}, \"time_alignment\": {\"matched_clips\": 69, \"max_error_sec\": 0.0, \"tolerance_sec\": 1e-09}}"
    }
  ]
}
