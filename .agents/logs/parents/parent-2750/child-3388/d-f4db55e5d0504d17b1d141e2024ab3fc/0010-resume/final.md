M2・M3 の同一 val 64件を照合しました。vLLM は速くなりましたが、両モデルともラベル一致95%以上の条件を満たさなかったため、本番は Transformers の batch size 4 を採用しました。 [子Issueの検証記録](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7373267761)

| モデル | Transformers → vLLM（件/秒） | ラベル一致 | パースエラー率差 |
| --- | --- | ---: | ---: |
| M2 | 0.456 → 0.814 | 0/64 | 0ポイント |
| M3 | 0.430 → 0.959 | 0/64 | 100ポイント |

比較 CLI の `--output` 登録漏れを修正しました。修正コミットは `93703de6d3eb195d057256bff15e2350c3b751f0` で、関連14件と pre-commit が通過しています。push 前規約テストは実行中です。

`submit.sh --cpus 1` で M1 の A0 本番を投入しました。LSF **3473**、run ID `20261203T090843Z-cde6` は開始前検査に進んでいます。M1 の val 848件と Drive 保存の確認後、M2・M3 を順次実行します。M4 はその後です。本番前のGPU割当時間は37分18秒でした。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T090830Z_394e75e4c877_eval-3388-production-m123","20261203T090830Z_b213c820ddc0_prepush"]}}