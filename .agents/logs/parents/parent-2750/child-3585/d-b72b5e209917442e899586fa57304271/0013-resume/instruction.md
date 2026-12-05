## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T152356Z_efefb2eeacb3_i3585-m2-a1-prepare-train",
      "name": "i3585-m2-a1-prepare-train",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 1674.269,
      "log": "[local path]",
      "log_excerpt": "    \"numpy\": \"2.3.5\",\n    \"tokenizers\": \"0.23.3\",\n    \"transformers\": \"5.24.1\"\n  },\n  \"split\": \"train\",\n  \"supervised_tokens\": 172329,\n  \"text_bytes\": 315583640,\n  \"tokens\": 9829209,\n  \"train_manifest_sha256\": \"ae2169b18666453fc0c76302764f22f1b6039092bac640641fe9a31b28cc6db3\",\n  \"vision_manifest_sha256\": \"c45175603e80e0fee434b0b9c3b25c163ab26a07c30b2cfe94fcaa329c8e611a\",\n  \"visual_tokens\": 7819900\n}"
    }
  ]
}
