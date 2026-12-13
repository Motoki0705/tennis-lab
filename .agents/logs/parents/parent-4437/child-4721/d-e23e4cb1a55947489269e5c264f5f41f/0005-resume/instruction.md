## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261213T095457Z_7d5e172cad38_i4721-preserve-web1080-470",
      "name": "i4721-preserve-web1080-470",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1251.818,
      "log": "[local path]",
      "log_excerpt": "Archive readback 300 clips 144315 frames\nArchive readback 320 clips 157422 frames\nArchive readback 340 clips 165580 frames\nArchive readback 360 clips 174187 frames\nArchive readback 380 clips 189170 frames\nArchive readback 400 clips 199654 frames\nArchive readback 420 clips 207903 frames\nArchive readback 440 clips 217560 frames\nArchive readback 460 clips 230310 frames\n060, \"jpeg_bytes\": 72926267202, \"jpeg_dimensions\": [1920, 1080], \"verified_shard_sha256\": 470, \"verified_frame_sha256\": 234060, \"verified_decodes\": 234060, \"verified\": true, \"clip_receipt_sha256\": \"673a18ab924ab9d61f6652bf9e17b9280c1aad56eff153c907caea6aca979efe\", \"preserved_blocks\": 72927604736, \"before_deletion_links\": 3, \"head\": \"1ba8c01836b44bc027257e25ae06315277780868\", \"elapsed_s\": 1194.948}\ntimer restored {'NextElapseUSecRealtime': 'Mon 2026-12-14 05:42:24 JST', 'ActiveState': 'active', 'SubState': 'waiting', 'UnitFileState': 'enabled'}\nArchive verified. No deletions performed."
    }
  ]
}
