#3806 の修正版 `56ed83f94abc96552df7d6267e79c0fde1ecf05e` をコミットしました。短い観測窓で裏付けられた接触を区間選択に残し、同じ選手の到達範囲で競合した打球候補の時刻を証拠に保存します。

初回の train では、勝者が決まった点が現行25点から12点に減りました。`certain` の誤り3件はすべて重複打球で、バウンドは66件すべて一致しました。この結果から、修正版では `certain` の対象をバウンドに絞りました。 [#3806 の進捗記録](https://github.com/Motoki0705/tennis-lab/issues/3806#issuecomment-7492708460)

回帰349件、Ruff、mypy が通過しました。train 47点の再計測と PostgreSQL 回帰を登録しました。再開後は既決点の維持、種類別の精度、`certain` の誤り件数を確認します。val の照合は条件の固定後に行います。 [回帰ログ](https://github.com/Motoki0705/tennis-lab/blob/56ed83f94abc96552df7d6267e79c0fde1ecf05e/outputs/issue-3806/implementation-unit-revision.log)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T185119Z_9bdd26f90e0d_i3806-trajectory-train-revision","20261207T185122Z_003c532070c2_i3806-trajectory-postgres-revision"]},"pr":null,"head":"56ed83f94abc96552df7d6267e79c0fde1ecf05e","verification":[{"status":"passed","summary":"物理・イベント・得点判定の回帰349件、Ruff、mypyに合格"},{"status":"not_run","summary":"修正版のV6 train・PostgreSQL回帰はジョブ登録済み。valは条件固定後に実施"}]}