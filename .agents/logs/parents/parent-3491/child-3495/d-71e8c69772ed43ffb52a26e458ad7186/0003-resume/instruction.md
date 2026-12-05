## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T002442Z_9b8f6b8e6183_e004-train-intervals",
      "name": "e004-train-intervals",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 729.733,
      "log": "[local path]",
      "log_excerpt": "HEAD daf09f98bd8a826d793bb8d1b52b18f67c72c17e\nde match_complete --split train --candidate E004 --players [local path] --terminal-reference data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json --terminal-reference-sha256 897388b61f9dfcf609222979d429e2a6bf63e7973543ce8631ccbeab5723c654 --team-statistics[local path]  outputs/e004/E004.json\n1624 train cells; 28 mode/condition groups with unchanged confirmation results\nMax condition wall 10.627s, peak RSS 1040196 KiB\nc8dedf9c16df4ff4d6c845eaa9767bcf0503337385dcb43b839a048711af98ee  outputs/e004/baseline.json\nbe86d19331f3dd2aff284ca79fde242e30b2dd7347e1d4cfbcde849eeef83371  outputs/e004/E004.json\n42e843db422b330342b89fb4c99a881ba8f6d2e16e82a35233c2822c54244a09  outputs/e004/comparison.json\nd69b5d5f1a4b249b1f5749dc6017b041ce797d9cb7fdfd0b26865383219e1c7f  outputs/e004/intervals.csv\n000ed19991f0a3dad0fc509d044d61b3274e09498417f2b79ecc7b365338f6df  outputs/e004/summary.csv"
    }
  ]
}
