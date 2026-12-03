## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T044538Z_ff9e4679ec8a_c18-frozen-evaluation",
      "name": "c18-frozen-evaluation",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 110.602,
      "log": "[local path]",
      "log_excerpt": "Saved outputs/match-sequence/final-scored/observed-unknown-match_default.json\nSaved outputs/match-sequence/final-scored/observed-c2-match_default.json\nSaved outputs/match-sequence/final-scored/oracle_clip-c2-match_default.json\nSaved outputs/match-sequence/final-scored/observed-unknown-gt_id.json\nSaved outputs/match-sequence/final-scored/observed-c2-gt_id.json\nSaved outputs/match-sequence/final-scored/oracle_clip-c2-gt_id.json"
    }
  ]
}
