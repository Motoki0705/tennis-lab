マージコミット `4439bae528b50f0b3862f75fd21c030854cd4860` で、既定の共通ベースLoRAが4モデルを選び、固定A1サンプルを実データから展開できることを確認しました。

共有queueの排他枠に検証ジョブを1本登録しました。制限時間は360秒です。ジョブ完了後に、4モデルの応答とJSONL、DB QAの503、待受の終了、排他枠とVRAMの解放を照合し、結果を #4067 に記録します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203134783321359994_2026-12-10T01-13-36-678640005Z_3902574_i4067-postmerge-4439bae5-smoke.job"]},"pr":4081,"head":"27dc17b11462b92a47ecae87b3e09760642fce2b","verification":[{"status":"passed","summary":"mainのマージコミット4439bae528b50f0b3862f75fd21c030854cd4860で既定のLoRA 4モデルと固定A1サンプルの実データ展開を事前確認"}]}