[PR #3632](https://github.com/Motoki0705/tennis-lab/pull/3632) に `451136307a050127051a6c4bf97e3cab02eef62d` を push しました。

結合テスト2件を修正し、0012 のサーブ分析、0011 のショット分析、ライン判定参照、Auto スコアの各ダウングレード拒否に到達することを確認しました。

専用 PostgreSQL で analytics 結合テスト全73件が通過しました（165.90秒）。prepush 290件（304.92秒）と pre-commit も通過し、結果をPRに記録しました。既存16コンテナの状態・マウント・ポートは検証前後で一致しました。

push 後の CI は親 CLI に引き渡します。390px のブラウザテストは [#3648](https://github.com/Motoki0705/tennis-lab/issues/3648) の担当範囲です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}