#3307 の評価CLIを `codex/parent-3277-issue-3307-primary` に実装しました。HEAD は `c0ec620c477c108c22ee1f64d4cf1658b8889920` です。

関連pytestは新規14件を含む60件が通過し、pre-commitのruff・mypyも通過しました。testの事前登録なしの拒否と、登録済みの許可は人工データで確認しました。

v6 validation 11 clipの参照生成・同一HEADでの独立2回再生・採点と、v5 E0 validationの再採点をCPUジョブとして起動しました。実データの結果を受け取った後、基準値・公開物との差・参照SHA-256・v5 parityを照合し、規約テストとPR作成へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T003149Z_e84c4ea04f7b_i3307-v6-val","20261203T003154Z_301015cd6b27_i3307-v5-parity"]}}