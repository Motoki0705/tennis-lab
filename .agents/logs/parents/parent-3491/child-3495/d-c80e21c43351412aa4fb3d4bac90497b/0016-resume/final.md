**val の `clip_002` は、E009 を無効にした場合だけ終了原因の確定が戻りました。** E009 内の個別規則への帰属は未確定です。train では同じ再開保留に、ライン際、3D接触の裏づけ不足、接触の不確かさ、点の区間末尾という4つの理由が合流しました。 [E014 の記録と全該当点](https://github.com/Motoki0705/tennis-lab/blob/2b73f9bb0492e77c87663d4eb6377709ff02fc84/knowledge/research/match-sequence-confirmation/experiments/E014.md)

| 選択肢 | 主評価の誤確定 | ストレスの誤確定 | E4 ±4フレームの勝者保持 |
|---|---:|---:|---|
| A 現行の E012 | 0 | 0 | 10・8・10/25 |
| B サービスボックスの3D裏づけ要件を外す | 0 | 1 | 18・21・21/25 |
| C 実測の反発を追加の裏づけに使う | 0 | 0 | 10・8・10/25 |

結果は両モードで一致しました。B では第2サーブ結果が46件多く正しく確定し、E4 ±4フレーム・seed 43 の `clip_041` で、参照上はフォルトの第2サーブに誤確定が1件戻りました。C の追加条件を満たした例は対象58組中0組でした。

train の無介入では、対照で正しかった開始・終了位置の6件が E012 で保留になりました。対照自体の誤確定は0件です。E009 全体を外すと、主評価で誤確定が1件戻り、E4 のストレス6条件すべてで経路が不成立になりました。

記録コミット `2b73f9bb0492e77c87663d4eb6377709ff02fc84` を `codex/parent-3491-issue-3495-e002` に push しました。`kg_validate` はエラー・警告ともに0件です。 [#3495 の実行証拠](https://github.com/Motoki0705/tennis-lab/issues/3495#issuecomment-7431304944) ・ [Knowledge CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47474887569)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}