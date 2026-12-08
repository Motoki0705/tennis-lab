親判断を反映し、[PR #3965](https://github.com/Motoki0705/tennis-lab/pull/3965) を更新しました。適用済みの移行履歴を残す理由をREADMEとIssueに記載し、mainとの競合がないことを確認しました。 [Issueの検証記録](https://github.com/Motoki0705/tennis-lab/issues/3944#issuecomment-7508140704)

- PostgreSQL 17の結合テスト3件が16.42秒で合格しました。`0016` からのupgradeで行と根拠が保たれ、9つのCHECK制約と2つの一意制約が不正な書き込みを拒否しました。downgrade後の行もupgrade前と一致しました。
- PRのHEADでpush前規約テスト370件が371.09秒で合格しました。pre-commitも通過しました。
- Web文言テスト1件は、対照と候補の両方で日本語ラベル4件の不足により失敗しました。テスト名とキーを既存の不具合としてPR本文に記載しました。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3965,"head":"6491f4fcf126951168f2eaefd326e3ab7b3f1961","verification":[{"status":"passed","summary":"PostgreSQL結合テスト3件。0016からの行保持、9つのCHECK制約と2つの一意制約、downgrade後の行の一致を確認"},{"status":"passed","summary":"対象HEADでpush前規約テスト370件が371.09秒で合格。pre-commitに合格し、mainとの競合0件を確認"},{"status":"passed","summary":"実試合比較では全40表の行数、29表の行ID、統計3,412セル、Web API 162応答が一致"},{"status":"failed","summary":"対照と候補で再現する既存のWeb文言テスト1件。日本語ラベル4件のキーをPR本文に記載"}]}