## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T021728Z_3e58bcde7129_corpus-review-round3-final-prepush",
      "name": "corpus-review-round3-final-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 203.526,
      "log": "[local path]",
      "log_excerpt": "ERROR: knowledge/runs/run-i3276-meiji-v6-analytics/v5-v6-hybrid-01.csv: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3276-meiji-v6-analytics/v5-v6-hybrid-02.csv: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3276-meiji-v6-analytics/v5-v6-hybrid-03.csv: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3276-meiji-v6-analytics/v5-v6-hybrid-04.csv: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3276-meiji-v6-analytics/v6-input-audit.json: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3276-meiji-v6-analytics/v6-reference-sha256.txt: removed file is missing its deletion record\nERROR: knowledge/runs/run-i3276-meiji-v6-analytics/v6_inputs.py: removed file is missing its deletion record\nERROR: knowledge/runs/run-meiji-v6-player-observations/README.md: removed file is missing its deletion record\nERROR: knowledge/runs/run-meiji-v6-player-observations/metrics.json: removed file is missing its deletion record\nERROR: knowledge/runs/run-meiji-v6-player-observations/repro.sh: removed file is missing its deletion record\nERROR: tennis_scene: .sequence must retain at least base allocation 179, even after deleting nodes\n849 nodes (798 run, 51 group) in ./knowledge/nodes — 35 error(s), 0 warning(s)."
    }
  ]
}
