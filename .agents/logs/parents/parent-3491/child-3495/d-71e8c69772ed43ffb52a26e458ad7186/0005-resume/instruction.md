## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T005201Z_836093ad7697_e005-rejection-slack",
      "name": "e005-rejection-slack",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1085.292,
      "log": "[local path]",
      "log_excerpt": "E004 k=0 and pinned train scores reproduced across 28 mode/condition runs\n4872 interval cells; 36 unresolved train reference entries\nk=0: overlaps 1528/1540, max condition 11.154s/1040028 KiB\nk=1: overlaps 1528/1540, max condition 12.620s/1040028 KiB\nk=2: overlaps 1540/1540, max condition 13.994s/1040028 KiB\n3475310c509d386493554352c93e606277788ec4afd045218beac1956fb5e44d  outputs/e005/E005.json\n42e843db422b330342b89fb4c99a881ba8f6d2e16e82a35233c2822c54244a09  outputs/e005/comparison.json\ne47d134449099fb2e3c7f12ba7972901789708a53361ad2ac385885edf5d2473  outputs/e005/intervals.csv\n6ffed72a0186f90e917d02fd0a79963f57f4e8dde16a613adc5fd4d90a4d02db  outputs/e005/summary.csv\naeaa4059239e18c4016ebe06762ed4d350d96ab2ffcabdb942a54d9205c3de6a  outputs/e005/recoveries.csv\n7bc37d6c1456e479fd7f353a92a06764a68c56c4af50be54536aca93d8f7c59c  outputs/e005/reference_ranges.csv\nfb39998693a3f1d038323d9be989839588da8d7d4d6a0ffa2c1df97857630b5b  outputs/e005/player_view.csv"
    }
  ]
}
