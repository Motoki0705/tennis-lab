正式レビューの4件を修正し、`pilot-3145-v2` と `expanded-3145-v2` を固定しました。原文・抽出JSON・台帳はv1とバイト一致し、source IDとlocatorを引き継いでいます。

- 全cleanファイルをmanifestのSHA-256で照合するようにしました。同じtoken数の本文改変と、未選定JSONの破損・欠落を拒否することを確認しました。
- 適用範囲や分類を欠く規則資料と、大会限定の資料を一般セルから除外しました。充足／版未確定／不足はpilotで **10／5／19 → 9／5／20**、初回拡張で **23／5／6 → 21／5／8** です。
- 硬式の `service_let` と `unknown` を不足に訂正しました。#3146向けに、Tennis Canadaの選定除外1節と、Jalaliらを接触前の方向予測に限定する変更を [出典別差分](https://github.com/Motoki0705/tennis-lab/blob/70c5072cb5de9d75209e301fe6a95a4178117932/data/tennis_domain_corpus/expanded-3145-v2/collection-review-delta.json) に記録しました。訂正後の拡張版は124章節・71,817 tokenです。

関連pytestは54件成功し、両v2版の再監査結果は保存済みJSONと一致しました。修正commitは `45aaa113028ee6bb112779ef623cb6203ab5c276`、新HEADは `70c5072cb5de9d75209e301fe6a95a4178117932` です。push前規約テストの結果を受け取ったターンで確認し、[PR #3234](https://github.com/Motoki0705/tennis-lab/pull/3234) を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T052817Z_7aa9171a05f2_corpus-3145-review-round1-prepush"]}}