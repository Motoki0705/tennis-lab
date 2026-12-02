試行では22知識IDと教材45文を採用可と判定しました。候補101文のうち56文を除外し、採用候補はQwen3.5-4Bで1,635本文tokenでした。主な除外理由は、規則の適用版・大会方式が不明なことと、出典の観測範囲を越えた一般化です。 [#3146の試行記録](https://github.com/Motoki0705/tennis-lab/issues/3146#issuecomment-7336583979)

生成・検査6回の実測は、入力1,990,145 token、cache除外入力402,817 token、出力169,084 tokenでした。知識ID当たりではそれぞれ90,461、18,310、7,686 tokenです。

試行結果を反映した実装 `db0b1035524517482efa7ebce7a9ed470b8bc99a` は、関連pytest 53件とpre-commitを通過しました。残り4バッチは登録済みで、ローカル枠の空き待ちです。N版・M版の確定とPR作成は全バッチの審査後に行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T060021Z_9135d6582b89_tennis-corpus-curation-remaining"]}}