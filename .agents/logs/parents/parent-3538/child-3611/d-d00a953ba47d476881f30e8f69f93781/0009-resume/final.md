[PR #3631](https://github.com/Motoki0705/tennis-lab/pull/3631) の `main` 向けHEAD `b0170c858357a7b25718a9023d329625247dce99` で、ローカル検証とCIの成功を確認し、PR本文に記録しました。

- V6の位置1,580行とゾーン割合36セルが保存値とAPIで一致しました。Aが得点した32点の終点は候補64、分母17、欠測47です。
- Alembicの単一head、空DB構築、データ入り `0012` からの更新、旧版へのダウングレード拒否を確認しました。対象回帰325件、prepush 290件も成功しました。
- GitHub CIは16ジョブすべて成功しました。Tennis Webのfrontendも成功し、siteは差分による選択でスキップされました。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47548935164) · [Tennis Web](https://github.com/Motoki0705/tennis-lab/actions/runs/47548935157)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}