マージ後の確認は、main の `4439bae528b50f0b3862f75fd21c030854cd4860` で1ジョブで完了しました。 [#4067 の検証記録](https://github.com/Motoki0705/tennis-lab/issues/4067#issuecomment-7571588411)

- 共通ベースLoRAの4モデルを単一のvLLMサーバーに登録しました。vLLMとgatewayの待受は `127.0.0.1` のみでした。
- 固定A1サンプルを各モデルに1件送り、すべてHTTP 200でした。応答とJSONLで `weight_format=lora` と各モデルの条件名が一致しました。
- 360秒の期限で停止し、待受とプロセスグループの消滅、GPU排他枠の解放を確認しました。VRAMは12,820 MiBから起動前の19 MiBに戻り、queue占有は368.00秒でした。
- 素材未設定のDB QA要求はHTTP 503 `dataset_unavailable` を返しました。

コード変更はありません。val 64件は閾値なしの新しい受入条件に沿って既存の照合記録を参照しました。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4081,"head":"27dc17b11462b92a47ecae87b3e09760642fce2b","verification":[{"status":"passed","summary":"mainのマージコミット4439bae528b50f0b3862f75fd21c030854cd4860で、共有queueのall枠からLoRA 4モデルを単一サーバーで起動しループバック限定を確認"},{"status":"passed","summary":"固定A1サンプルは4モデルともHTTP 200で、応答とJSONLの配信形式・条件名が一致"},{"status":"passed","summary":"360秒の期限で停止し、プロセスグループ・待受・排他枠を解放。VRAMは19 MiBに復帰し、queue占有は368.00秒"},{"status":"passed","summary":"DB QA素材未設定時はHTTP 503 dataset_unavailable。結果を#4067のコメント7571588411に記録"}]}