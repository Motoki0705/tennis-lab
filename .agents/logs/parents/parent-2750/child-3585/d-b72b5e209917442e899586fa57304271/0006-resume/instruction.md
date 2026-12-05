## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261205T124452Z_a4cf20f63bbb_i3585-final-asset-verification",
      "name": "i3585-final-asset-verification",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 151.846,
      "log": "[local path]",
      "log_excerpt": "  \"val_verified_files\": 1434,\n  \"vllm_versions\": {\n    \"torch\": \"2.14.0\",\n    \"transformers\": \"5.22.0\",\n    \"vllm\": \"0.34.0\",\n    \"xgrammar\": \"0.2.8\"\n  },\n  \"weight_blobs\": {\n    \"model.safetensors-00001-of-00002.safetensors\": \"26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61\",\n    \"model.safetensors-00002-of-00002.safetensors\": \"cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188\"\n  }\n}"
    }
  ]
}
