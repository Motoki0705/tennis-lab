## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T052127Z_a0af9c7dedd8_c18-reference-guard-prepush",
      "name": "c18-reference-guard-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 19.019,
      "log": "[local path]",
      "log_excerpt": "ERROR: ./knowledge/runs/run-i3353-match-sequence/__pycache__/compare.cpython-311.pyc: run storage policy: unsupported-file-type (18106 bytes)\n854 nodes (803 run, 51 group) in ./knowledge/nodes — 1 error(s), 0 warning(s)."
    }
  ]
}
