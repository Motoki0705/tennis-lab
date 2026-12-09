## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・PR報告、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261209T145436Z_b1be9f0ed35e_i4068-recover-and-place-m2-base",
      "name": "i4068-recover-and-place-m2-base",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 981.966,
      "log": "[local path]",
      "log_excerpt": "\": \"model.safetensors-00001-of-00002.safetensors: byte 4757093272, HTTP 206, curl 28, range 'bytes 4736963749-4786963748/5329398688', bytes 20129523/50000000, curl: (28) Operation too slow. Less than 65536 bytes/sec transferred the last 50 seconds\", \"offsets\": {\"model.safetensors-00001-of-00002.safetensors\": 4757093272, \"model.safetensors-00002-of-00002.safetensors\": 2638779251}, \"retry_after\": 0}\nl\": \"model.safetensors-00001-of-00002.safetensors: byte 5066150801, HTTP 206, curl 28, range 'bytes 5057093272-5107093271/5329398688', bytes 9057529/50000000, curl: (28) Operation too slow. Less than 65536 bytes/sec transferred the last 50 seconds\", \"offsets\": {\"model.safetensors-00001-of-00002.safetensors\": 5066150801, \"model.safetensors-00002-of-00002.safetensors\": 2638779251}, \"retry_after\": 0}\n6-12-09T15:00:56.413573+00:00\", \"detail\": \"model.safetensors-00002-of-00002.safetensors: byte 2886238448, HTTP 206, curl 56, range 'bytes 2838779251-2888779250/3990429408', bytes 47459197/50000000, curl: (56) Recv failure: Connection reset by peer\", \"offsets\": {\"model.safetensors-00001-of-00002.safetensors\": 5329398688, \"model.safetensors-00002-of-00002.safetensors\": 2886238448}, \"retry_after\": 0}\n\": \"model.safetensors-00002-of-00002.safetensors: byte 3158709684, HTTP 206, curl 28, range 'bytes 3136238448-3186238447/3990429408', bytes 22471236/50000000, curl: (28) Operation too slow. Less than 65536 bytes/sec transferred the last 50 seconds\", \"offsets\": {\"model.safetensors-00001-of-00002.safetensors\": 5329398688, \"model.safetensors-00002-of-00002.safetensors\": 3158709684}, \"retry_after\": 0}"
    }
  ]
}
