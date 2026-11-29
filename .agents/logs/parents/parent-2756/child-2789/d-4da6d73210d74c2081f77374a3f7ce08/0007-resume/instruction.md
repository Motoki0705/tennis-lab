## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T084721Z_efd781bd8d35_tennis-scene-pytest-review1-2789",
      "name": "tennis-scene-pytest-review1-2789",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 818.365,
      "log": "[local path]",
      "log_excerpt": "15.78s call     tests/e2e/tennis_scene/test_publication_failures.py::test_publication_failure_exits_nonzero_and_keeps_failure_record[single]"
    },
    {
      "job_id": "20261129T084720Z_107bfc4b73bc_tennis-scene-postgres-review1-2789",
      "name": "tennis-scene-postgres-review1-2789",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 40.658,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 20 items\n\ntests/integration/tennis_scene/analytics/test_geometry_postgres.py ...   [ 15%]\ntests/integration/tennis_scene/analytics/test_hitter_postgres.py .....   [ 40%]\ntests/integration/tennis_scene/analytics/test_ingest_postgres.py ....    [ 60%]\ntests/integration/tennis_scene/analytics/test_postgres.py ........       [100%]\n\n============================= 20 passed in 25.55s ==============================\nreal 35.52\nuser 12.73\nsys 2.27"
    },
    {
      "job_id": "20261129T084720Z_ba9c0d5ed0e3_tennis-scene-smoke-review1-2789",
      "name": "tennis-scene-smoke-review1-2789",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 175.672,
      "log": "[local path]",
      "log_excerpt": "✔ a current playback failure is still reported (0.558435ms)\nℹ fail 0"
    },
    {
      "job_id": "20261129T084720Z_ecfc1b3e8c4c_tennis-scene-archives-review1-2789",
      "name": "tennis-scene-archives-review1-2789",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 117.924,
      "log": "[local path]",
      "log_excerpt": "Frozen V4: 69 clips, 829/21341 files checked by read_v4, manifest 8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c, 87.92s\nprojects.json: 69 clips, 4 cameras, score chain 68 links / 1 segments, SHA-256 950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0\nvideo_000/clip_000: v4/v5 index and archives, identity sidecars, original NPY parity, typed body_view_selection v1 with 4 selections, 6.95s\nvideo_000/clip_062: v4/v5 index and archives, identity sidecars, original NPY parity, typed body_view_selection v1 with 4 selections, 10.51s\nartifacts: 115.04s"
    }
  ]
}
