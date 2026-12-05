レビュー round 2 の4件を修正し、[PR #3631](https://github.com/Motoki0705/tennis-lab/pull/3631) に `90c6472080d5b69bd3819dbc2fd662cf6b67263a` を push しました。base は `main` です。

- 空ページを含む位置APIの世代照合と、再集計後の世代切り替えを確認しました。`0012` への降格拒否後も位置行と集計根拠が残りました。
- 固定V6の通常手順で位置1,580行、ゾーン割合36セルを照合しました。Aが得点した32点の終点は候補64、分母17、欠測47です。
- 専用DBで空DB構築に成功し、接続先の誤指定6ケースを初期化前に拒否できました。対象回帰328件、prepush 290件、pre-commit、契約型検査が通りました。

検証結果をPR本文に記録しました。GitHub CI は起動済みで、結果の確認は親に引き継ぎます。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}