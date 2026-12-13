## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261213T005353Z_2a73867ea6db_i4569-postmerge-equivalence-6bb0dd338",
      "name": "i4569-postmerge-equivalence-6bb0dd338",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 10023.706,
      "log": "[local path]",
      "log_excerpt": "ea1b704be1cd7f0db67ed7edcb4813e77f2bb09a8aa16afc733367310f53da1f  old/pixels.json\nea1b704be1cd7f0db67ed7edcb4813e77f2bb09a8aa16afc733367310f53da1f  new/pixels.json\n{\n  \"difference_count\": 0,\n  \"diffs\": []\n}\nd9586c441b1aa79446cef2d0576bce2b4dd51a7a3b40ed0a6dd8e3ec25008df8  old/augmentation.json\nd9586c441b1aa79446cef2d0576bce2b4dd51a7a3b40ed0a6dd8e3ec25008df8  new/augmentation.json\n{\n  \"difference_count\": 0,\n  \"diffs\": []\n}"
    }
  ]
}
