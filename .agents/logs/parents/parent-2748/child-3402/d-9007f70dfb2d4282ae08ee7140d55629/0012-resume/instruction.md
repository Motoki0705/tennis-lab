## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T134654Z_faf77189ac74_c22-review-game-rates",
      "name": "c22-review-game-rates",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 3179.157,
      "log": "[local path]",
      "log_excerpt": "confirmation/E2-0.2-s43: inspected both saved boundaries\nconfirmation/E2-0.2-s44: inspected both saved boundaries\nconfirmation/E2-0.3-s42: inspected both saved boundaries\nconfirmation/E2-0.3-s43: inspected both saved boundaries\nconfirmation/E2-0.3-s44: inspected both saved boundaries\nconfirmation/E4-1-s42: inspected both saved boundaries\nconfirmation/E4-1-s43: inspected both saved boundaries\nconfirmation/E4-1-s44: inspected both saved boundaries\nconfirmation/E4-2-s42: inspected both saved boundaries\nconfirmation/E4-2-s43: inspected both saved boundaries\nconfirmation/E4-2-s44: inspected both saved boundaries\nReview game rates: {'development': 180, 'train': 180, 'val': 180, 'test': 96}, 0 changed cells, 0 changed decisions"
    },
    {
      "job_id": "20261203T135419Z_8f0d98f0379c_c22-review-label-boundary",
      "name": "c22-review-label-boundary",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1270.931,
      "log": "[local path]",
      "log_excerpt": "local_jobs: waiting for local resources (cpu_slots: 10 reserved + 4 requested > 10 limit, memory_mib: 19456 reserved + 9216 requested > 26741 limit)\nE-control-0-s42: original projected and inferred in memory\nE-control-0-s42: labels_swapped projected and inferred in memory\n58 streams and both point boundaries match"
    },
    {
      "job_id": "20261203T135420Z_781747ac178f_c22-review-hitters",
      "name": "c22-review-hitters",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1541.128,
      "log": "[local path]",
      "log_excerpt": "confirmation/E2-0.2-s43: saved hitters checked\nconfirmation/E2-0.2-s44: saved hitters checked\nconfirmation/E2-0.3-s42: saved hitters checked\nconfirmation/E2-0.3-s43: saved hitters checked\nconfirmation/E2-0.3-s44: saved hitters checked\nconfirmation/E4-1-s42: saved hitters checked\nconfirmation/E4-1-s43: saved hitters checked\nconfirmation/E4-1-s44: saved hitters checked\nconfirmation/E4-2-s42: saved hitters checked\nconfirmation/E4-2-s43: saved hitters checked\nconfirmation/E4-2-s44: saved hitters checked\n110 matched visual labels, 372 saved condition/boundary/split summaries"
    },
    {
      "job_id": "20261203T135420Z_f10f634600ec_c22-review-primary-prepush",
      "name": "c22-review-primary-prepush",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1497.131,
      "log": "[local path]",
      "log_excerpt": "plugins: cov-7.1.0, hydra-core-1.3.6, anyio-4.13.0, xdist-3.8.0\ncollected 99 items\n\ntests/e2e/development/test_architecture_boundaries.py .................. [ 18%]\n..............................                                           [ 48%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 54%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 77%]\n.....................                                                    [ 98%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [100%]\n\n======================== 99 passed in 240.01s (0:04:00) ========================\nPre-push pytest exited 0 in 244.76s"
    }
  ]
}
