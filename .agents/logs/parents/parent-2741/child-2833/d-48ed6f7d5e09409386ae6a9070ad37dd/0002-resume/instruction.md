## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T080247Z_c870827485b2_meiji-val-search",
      "name": "meiji-val-search",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 974.256,
      "log": "[local path]",
      "log_excerpt": "Predicted G8-cont video_000/clip_033 (8/11)\nPredicted G8-cont video_000/clip_045 (9/11)\nPredicted G8-cont video_000/clip_047 (10/11)\nPredicted G8-cont video_000/clip_063 (11/11)\nScored val R with both references at (10, 4, 20)\nScored val C with both references at (10, 4, 20)\nScored val W1 with both references at (10, 4, 20)\nScored val W8 with both references at (10, 4, 20)\nScored val G1 with both references at (10, 4, 20)\nScored val G8 with both references at (10, 4, 20)\nScored val G8-cont with both references at (10, 4, 20)\nVal complete; K-pair settings {'W': 'wide', 'G': 'loose'}; recommendation C"
    }
  ]
}
