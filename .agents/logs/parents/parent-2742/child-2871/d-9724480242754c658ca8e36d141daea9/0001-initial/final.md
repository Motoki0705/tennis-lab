#2871の実装と検証を完了し、main向けのready PRを作成しました。CIは実行中です。 [PR #2874](https://github.com/Motoki0705/tennis-lab/pull/2874)

- Branch `codex/parent-2742-issue-2871-primary`
- HEAD `979107b6059a9e9439f5f57a22c8552ca8633003`
- 採点mask固定commit `08bff9311183555ade7423b68dea5984672f63fe`

traceにSMPL正面の円周角、合成・腰・肩別の角度、支持視点数、顔点のconfidence、判定不能理由、2D左右交換疑いを追加しました。元frame・timestamp・raw player ID・body segment IDで `R_final` と結合できます。既存の幾何6列は保存traceと全行一致しました。

| 固定validation 11 clip・36,380行 | 主条件（鼻・両耳） | D0（両眼も使用） |
| --- | ---: | ---: |
| 体幹の無向軸 | 94.87% | 94.87% |
| 顔で前後を決定 | 87.69% | 87.95% |
| 強い支持・採点対象 | 28,483行（78.29%） | 28,540行（78.45%） |
| CPU replayの最終正面との円周差 中央値 / P95 | 4.58° / 17.29° | 4.59° / 17.45° |

D0の支持maskは#2743の保存表と全行一致しました。旧v1とD0の共通31,742行では、517行に0.001°超の差がありました。clip_045の1行では、耳と眼の選択によって180°の差が出ました。 [照合表と判定不能理由](https://github.com/Motoki0705/tennis-lab/blob/979107b6059a9e9439f5f57a22c8552ca8633003/knowledge/runs/run-meiji-heading-reference/README.md)

clip_012の奥側 raw ID 3では、cam2の採用2D観測がf780–784で欠けました。f781→787で公開meshの正面は157.49°、幾何参照は6.80°変化しました。両端は採点条件を満たさず、急変の原因は未確定です。 [4視点動画](https://github.com/Motoki0705/tennis-lab/blob/979107b6059a9e9439f5f57a22c8552ca8633003/outputs/heading-reference/checked-validation/clip_012/clip-012-heading-reference.mp4)

pytest 36件、pre-commitのruff・mypy、knowledge検証が通過しました。v5の21,412ファイルのチェックサムと、v1/v5間の69 clipの人物componentも照合済みです。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}