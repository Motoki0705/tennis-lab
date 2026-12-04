## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T124319Z_4fff2701b627_c19-final",
      "name": "c19-final",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 359.743,
      "log": "[local path]",
      "log_excerpt": "Starting roots-gt\nFinished roots-gt: {'arcs': 4634520, 'cpu_seconds': 32.417515194, 'peak_rss_kib': 1511984, 'states': 50336, 'wall_seconds': 33.1432345599751}\nStarting wrists-gt\nFinished wrists-gt: {'arcs': 4634520, 'cpu_seconds': 32.888242337, 'peak_rss_kib': 1519056, 'states': 50336, 'wall_seconds': 33.7574244220159}\nStarting without-service-order\nFinished without-service-order: {'arcs': 4313828, 'cpu_seconds': 32.810149443, 'peak_rss_kib': 1477944, 'states': 50336, 'wall_seconds': 34.72905713401269}\nStarting without-end-changes\nFinished without-end-changes: {'arcs': 9761600, 'cpu_seconds': 66.820565328, 'peak_rss_kib': 2273040, 'states': 178536, 'wall_seconds': 68.24487180099823}\nStarting without-game-boundary\nFinished without-game-boundary: {'arcs': 5077808, 'cpu_seconds': 36.660162554, 'peak_rss_kib': 1573088, 'states': 68976, 'wall_seconds': 41.19799332600087}\nStarting coarse-events\nFinished coarse-events: {'arcs': 4527704, 'cpu_seconds': 31.182556724, 'peak_rss_kib': 1496540, 'states': 50336, 'wall_seconds': 44.27924475198961}"
    }
  ]
}
