## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261203T123445Z_bdc28393f5b5_c19-development",
      "name": "c19-development",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 347.936,
      "log": "[local path]",
      "log_excerpt": "Starting roots-gt\nFinished roots-gt: {'arcs': 4634520, 'cpu_seconds': 31.595322291, 'peak_rss_kib': 1512232, 'states': 50336, 'wall_seconds': 32.30603162699845}\nStarting wrists-gt\nFinished wrists-gt: {'arcs': 4634520, 'cpu_seconds': 31.555339151, 'peak_rss_kib': 1519576, 'states': 50336, 'wall_seconds': 31.685056480986532}\nStarting without-service-order\nFinished without-service-order: {'arcs': 4313828, 'cpu_seconds': 31.771642426, 'peak_rss_kib': 1477508, 'states': 50336, 'wall_seconds': 31.793967685982352}\nStarting without-end-changes\nFinished without-end-changes: {'arcs': 9761600, 'cpu_seconds': 65.019293595, 'peak_rss_kib': 2273216, 'states': 178536, 'wall_seconds': 65.06072866098839}\nStarting without-game-boundary\nFinished without-game-boundary: {'arcs': 5077808, 'cpu_seconds': 36.023100139, 'peak_rss_kib': 1573252, 'states': 68976, 'wall_seconds': 36.07565878899186}\nStarting coarse-events\nFinished coarse-events: {'arcs': 4527704, 'cpu_seconds': 29.738352245, 'peak_rss_kib': 1508756, 'states': 50336, 'wall_seconds': 29.786854931997368}"
    }
  ]
}
