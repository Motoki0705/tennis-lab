[設計草案](https://github.com/Motoki0705/tennis-lab/blob/f904bf6d1dd2c02a335618ea26fb0048419b7790/src/tasks/event_vlm/domain_corpus/DESIGN.md)と、出典台帳・取得・抽出・重複検査・JSONL/Parquet出力の基盤をコミットしました。ブランチは `codex/parent-2750-issue-3143-primary`、HEADは `f904bf6d1dd2c02a335618ea26fb0048419b7790` です。設計の確定後にpushとPR作成へ進みます。

pytestは新規26件と既存2件の計28件が成功し、pre-commitのRuff・mypyと `uv lock --check` も通過しました。実資料スモークではJSTA 3件とFrontiers 1件を取得し、79節・ページを抽出しました。完全一致・近似候補は0件でした。英語論文で関連記事カードを拾う問題を修正し、同じ原文から本文29節を再抽出しました。PDFの図表に依存する箇所とJSTA解説の適用規則版は、整備時の照合事項です。原文はstorage tierの複製対象から外れる所有者専用領域に保存しました。 [#3143の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3143#issuecomment-7318322356)

| 親の決定項目 | 推奨値と根拠 |
| --- | --- |
| 必須セル | 両競技で13 subtypeと補助4領域の計34セル。`unknown` は判別不能条件を扱い、no-let方式の打ち直し例などは方式単位で適用外とする。 |
| 独立出典数 | 原則2件。下手サーブ、センターボレー、サービスレット、`unknown` は1件とし、希少な観測知識や版固有の規則を押さえる。規則の結論には対象版の一次資料か適用範囲を明示した公式解説を求める。 |
| 規模・費用 | Pilotは独立出典24件、160節、本文10万tokenまで。AI作業は入力50万・出力10万tokenを上限案とし、消費クレジットを実測する。初回拡張は実測費用の4倍を上限候補とする。 |
| 監査・終了 | 固定48件＋新規24件を各回2名で独立監査。最小差は根拠・条件保持率5ポイントと知識密度の相対5%。最大4ラウンドとし、両指標が最小差以内で新規充足セルがない比較が2回続けば停滞とする。 |

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}