`expanded-3145-v2` に切り替え、原資料26件・124章節の `curated-3146-v2` clean層を生成しました。clean manifestのSHA-256は `fd2447d7b2b9f6eeada7ff34d97eda3b85b0ab84214ed8206807b4ac9e49fdd7` です。

試行で採用した22知識ID・教材45文は、v2の出典・章節・適用範囲との照合を通過しました。削除されたTennis Canada節を引用した知識候補2件・教材候補5文は除外ログに記録しました。LSUの項目は2025年学内大会に限定しています。 [#3146の再照合記録](https://github.com/Motoki0705/tennis-lab/issues/3146#issuecomment-7336977655)

依存PRの取込境界は `405b8a8de73bfc92ba39c10a3cead57b5f322f44`、実装HEADは `5fa6924d289d821e9e8984cd929a68b988c1acc0` です。関連pytest 63件とpre-commitが通過しました。試行分を累計費用に含め、残り4バッチをv2で起動しました。N版・M版とPRは審査結果の集計後に確定します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T062059Z_de0e88175cc3_tennis-corpus-curation-v2-remaining"]}}