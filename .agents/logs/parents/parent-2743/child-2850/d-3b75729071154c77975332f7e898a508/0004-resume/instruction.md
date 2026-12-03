## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T070522Z_8d3a2b804a2b_i2850-review-clip033",
      "name": "i2850-review-clip033",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 91.091,
      "log": "[local path]",
      "log_excerpt": "video_000/clip_033 {'verified_input': 12.340012094995473, 'model': 3.312451741003315, 'comparison': 47.946673743994324}\nCompared 1 clips on CPU in 66.57 s\nelapsed_wall_s=79.05 peak_rss_kib=1271068\nE0 mesh 1652 / 1660 new_mesh 0 common_P95_px 10.681339663480239 missing_points 467 changed_metrics []\nE1 mesh 1652 / 1660 new_mesh 0 common_P95_px 11.254973810337379 missing_points 467 changed_metrics []\nE2 mesh 1652 / 1660 new_mesh 0 common_P95_px 10.69099462622841 missing_points 467 changed_metrics []\nE4 mesh 1660 / 1660 new_mesh 8 common_P95_px 10.681339663480239 missing_points 0 changed_metrics []\nE4 ID5 frames364-371 observed [True, True, True, True, True, True, True, True] pose_valid [True, True, True, True, True, True, True, True] pose_rejection ['none', 'none', 'none', 'none', 'none', 'none', 'none', 'none']\nE5 mesh 1660 / 1660 new_mesh 8 common_P95_px 10.681339663480239 missing_points 0 changed_metrics []\nE5 ID5 frames364-371 observed [True, True, True, True, True, True, True, True] pose_valid [True, True, True, True, True, True, True, True] pose_rejection ['none', 'none', 'none', 'none', 'none', 'none', 'none', 'none']\nraw fingerprints, masks, and all five published artifacts verified"
    },
    {
      "job_id": "20261129T070523Z_bb4acf8044ae_i2850-review-config-audit",
      "name": "i2850-review-config-audit",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 181.442,
      "log": "[local path]",
      "log_excerpt": "rootdir: [local path] pyproject.toml\nplugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 2 items\n\ntests/unit/utils/configuration/test_audit.py .                           [ 50%]\ntests/unit/utils/configuration/test_contracts.py .                       [100%]\n\n============================= slowest 2 durations ==============================\n37.76s call     tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\n0.01s setup    tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit\n======================== 2 passed in 169.75s (0:02:49) ========================="
    }
  ]
}
