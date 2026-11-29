## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T065106Z_1b681fe4d4af_i2775-v5-pytest",
      "name": "i2775-v5-pytest",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 53.586,
      "log": "[local path]",
      "log_excerpt": "==================================== ERRORS ====================================\n______ ERROR collecting tests/unit/tennis_scene/analytics/test_ingest.py _______\nImportError while importing test module './tests/unit/tennis_scene/analytics/test_ingest.py'.\nTraceback:\nE   ModuleNotFoundError: No module named 'alembic'\n4.05s call     tests/integration/tennis_scene/test_identity_linking_batch.py::test_failed_clip_blocks_video_publication\n0.41s setup    tests/integration/tennis_scene/test_identity_linking_batch.py::test_failed_clip_blocks_video_publication\nERROR tests/unit/tennis_scene/analytics/test_ingest.py - ImportError while im...\n======================== 197 passed, 1 error in 50.31s ========================="
    },
    {
      "job_id": "20261129T065106Z_76a3e537583d_i2775-verify-meiji-v5",
      "name": "i2775-verify-meiji-v5",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 998.791,
      "log": "[local path]",
      "log_excerpt": "      \"events\": 111,\n      \"net_clips\": 5,\n      \"net_events\": 6\n    },\n    \"test\": {\n      \"clips\": 11,\n      \"events\": 95,\n      \"net_clips\": 4,\n      \"net_events\": 4\n    }\n  }\n}"
    },
    {
      "job_id": "20261129T065106Z_17181bd7dfd4_i2775-knowledge-check",
      "name": "i2775-knowledge-check",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 30.008,
      "log": "[local path]",
      "log_excerpt": "797 nodes (746 run, 51 group) in [local path] — 0 error(s), 0 warning(s).\nERROR: run-i2775-player-identity-cache-regression: file $script_directory/regression.py (not tracked at HEAD (untracked or generated file))"
    }
  ]
}
