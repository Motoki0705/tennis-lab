**V6 の Hybrid に使う選手 ID を確定してください。** #3276 は `annotation` を指定していますが、C5 の Hybrid は GT と同じイベント・スコアに `auto_link` を組み合わせる条件です。#3276 の指定を優先し、V6 の GT と Hybrid が同じ入力を使うことと、V5→V6 の Hybrid 差に ID 方針の変更が含まれることを明記する案を推します。C5 と同じ入力方針を優先する場合は、V6 の Hybrid にも `auto_link` を使う判断が必要です。 [#3276](https://github.com/Motoki0705/tennis-lab/issues/3276) · [C5 の実行記録](https://github.com/Motoki0705/tennis-lab/tree/main/knowledge/runs/run-i2939-meiji-analytics-comparison)

- **入力監査**　指定の V6 ハッシュ3件が一致しました。配置済みで注釈 ID が未解決の行は1,970件でした。内訳は `clip_013` 466、`clip_054` 751、`clip_056` 751、`clip_062` 2です。V6 Auto は全69本で取り込みと統計生成に成功し、DB 上の選手連結276件はすべて `auto_link` でした。
- **V5→V6 の予備比較**　全69本でボール配列345個とイベント注釈の一致を確認しました。Auto の `clip_019` では、V6 でフレーム469の選手 root が有効になり、打者と勝者を推定できました。この点が加わり、選手・ペアの第2サーブ時得点率2セルに上下限 `[0, 1]` が付きました。独立分母は両版とも0です。C5 の目視打者ラベルは11件でローカルトラックの対応が変わり、`clip_056/e009` の1件は V6 トラックを確定できませんでした。
- **C8 と再現性**　公開 V6 が宣言する V4 注釈のハッシュを終了原因 GT の取り込みが受理するよう修正しました。単体37件、PostgreSQL 結合6件、pre-commit が通過しました。C8 のダンプ生成・復元・配置、3モードの差表、無介入参照の2回生成照合は未完了です。

ブランチ `codex/parent-2748-issue-3276-primary`、HEAD `a4d5426132deee54ccee5eb89dbe87fe503c3b1d`。PR は未作成です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}