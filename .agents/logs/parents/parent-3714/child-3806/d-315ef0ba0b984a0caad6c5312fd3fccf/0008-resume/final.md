**補正の採用は見送り、記録専用 PR [#3823](https://github.com/Motoki0705/tennis-lab/pull/3823) を更新しました。**

固定版 `9f7efac333fc45e7cda5b68335116210fc6cc9e6` は、明治 V6 の既決31点の勝者と終了原因をすべて維持しました。train の `clip_016` が新たに得点台帳と一致し、勝者確定は **31→32/58点** でした。 [点ごとの比較](https://github.com/Motoki0705/tennis-lab/blob/9f7efac333fc45e7cda5b68335116210fc6cc9e6/outputs/issue-3806/refinement-development/points.csv)

val では `clip_047` の282・290フレームの別々のバウンドを1件にまとめたため、物理バウンドの再現率が **64/82→63/82** に低下しました。物理バウンドの `certain` は train 66/66、val 15/15で種別が一致しました。確度付け単独では勝者確定数・適合率・重複数が現行と同じでした。 [種類別の比較と再現手順](https://github.com/Motoki0705/tennis-lab/blob/9f7efac333fc45e7cda5b68335116210fc6cc9e6/outputs/issue-3806/refinement-development/report.md)

単体・回帰139件、PostgreSQL の対象回帰2件、Ruff・mypy が通過しました。記録 PR には train 12点の最小差分、規則ごとの比較、val の取りこぼしを収録し、保存表の再集計を確認しました。実装候補はローカルに保持しています。確度付け単独の採用を検討する場合は、受入条件を分けるか親の判断が必要です。 [#3806 の報告](https://github.com/Motoki0705/tennis-lab/issues/3806#issuecomment-7494354929)

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":3823,"head":"2efbb078a2a71cbf792cce41c6f9a38961e64318","verification":[{"status":"passed","summary":"固定版で既決31点の勝者・終了原因を全件維持。新規1点は台帳と一致し、物理バウンドcertainはtrain 66/66・val 15/15一致"},{"status":"failed","summary":"valのclip_047で異なる2回のバウンドを統合し、物理バウンドの再現率が64/82から63/82に低下。実装の採用を見送った"},{"status":"passed","summary":"単体・回帰139件、PostgreSQL対象回帰2件、Ruff、mypyに合格。記録PRの両評価を再集計し、knowledge検証でエラー・警告0"}]}