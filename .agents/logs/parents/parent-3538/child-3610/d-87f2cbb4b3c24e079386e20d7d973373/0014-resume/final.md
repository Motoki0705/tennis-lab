[PR #3632](https://github.com/Motoki0705/tennis-lab/pull/3632) に `f830c110229ed2edc106c157348b710f1e832ac7` を push しました。

重複クリップの打点サイドが食い違う試行と、レット・フォルトが競合する試行を理由付きで保留し、API と集計で同じ判定を使うようにしました。

V6 は94試行・91軌道・軌道保留3件で、サーブ指標48セルが API と `metrics generate` で一致しました。結果不明の6試行が各指標の分母から外れました。単体・契約149件、PostgreSQL・HTTP 10件、prepush 290件、pre-commit が通過しました。結果はPR本文に記録し、CI 確認は親 CLI に引き渡しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}