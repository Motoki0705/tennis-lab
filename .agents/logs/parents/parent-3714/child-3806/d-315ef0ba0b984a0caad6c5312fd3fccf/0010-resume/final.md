実装 PR と記録 PR を ready で提出しました。

- 実装 HEAD `8992a696b11d5741ac005a5f1cbef082c671b6b3` [PR #3826](https://github.com/Motoki0705/tennis-lab/pull/3826)
- 記録 HEAD `09f632cf0f23228a5651a359e29e42970860e3b4` [PR #3823](https://github.com/Motoki0705/tennis-lab/pull/3823)

Auto で勝者が決まった点は、58点中30点から #3798 で31点、今回32点に増えました。既決31点の勝者と終了原因を維持し、新たに決まった train の `clip_016` は勝者 A・終了原因 `out_wide` で得点台帳と終了原因 GT v2 に一致しました。 [全58点の前後比較](https://github.com/Motoki0705/tennis-lab/blob/09f632cf0f23228a5651a359e29e42970860e3b4/knowledge/runs/run-i3806-meiji-v6-racket-contact-refinement/measured/points.csv)

train・val とも、物理接触とプレー役割の種類別再現率を維持しました。物理打球の適合率は train で231/270→231/269、val で65/82→65/81。重複は train で8→7件、val で1→1件でした。物理バウンドの `certain` は train 66/66、val 15/15件が人手と一致しました。 [種類別の指標と時刻差](https://github.com/Motoki0705/tennis-lab/blob/09f632cf0f23228a5651a359e29e42970860e3b4/knowledge/runs/run-i3806-meiji-v6-racket-contact-refinement/measured/contacts.csv)

最終 HEAD で単体・回帰893件、専用 PostgreSQL 8件、push 前の規約検査296件、Ruff・mypy が通過しました。回帰で見つかった注釈側の来歴検査は修正済みです。規約検査は独立 job で272.63秒。記録側では3構成の再集計と knowledge 検査が通過しました。

物理打球には重複候補が8件残りました。ラケット接触への限定は先行評価で val を閲覧した後に決めています。V6 の球3Dには人手の2D座標が含まれ、test は11点の件数のみ確認しました。 [採用条件と残る課題](https://github.com/Motoki0705/tennis-lab/blob/09f632cf0f23228a5651a359e29e42970860e3b4/knowledge/runs/run-i3806-meiji-v6-racket-contact-refinement/README.md)

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3826,"head":"8992a696b11d5741ac005a5f1cbef082c671b6b3","verification":[{"status":"passed","summary":"V6 train・valで既決31点の勝者と終了原因を維持。追加のclip_016は参照と一致し、全種類の再現率を維持。確定バウンドは81/81件一致"},{"status":"passed","summary":"最終HEADで単体・回帰893件、専用PostgreSQL 8件、push前の規約検査296件、Ruff・mypyに合格"},{"status":"passed","summary":"記録PR #3823のHEAD 09f632cf0f23228a5651a359e29e42970860e3b4で3構成の再集計とknowledge検査に合格"}]}