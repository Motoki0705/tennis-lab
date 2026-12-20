#4839 の実装を `d928990d5a3bad8a047d17b82e4ab8bb4a47bab6` にコミットしました。対象 pytest 100 件、フロント 192 件、型検査、lint、pre-commit は合格しました。

人のサーブ結果が「不明」でも、試合系列で既に確定しているフォルトは次の番号の根拠に使います。人の記録は変更していません。

**独立ジョブ 2 件の結果待ちです。** 実データ照合、専用 DB の削除確認、拡大回帰、push 前の規約テストが残っています。再開後に結果を確認し、セル差分と見直し用の根拠表を添えて PR を作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261220T060736Z_bf99574c49ac_tl4839-accept-d928990d5","20261220T060736Z_ca6913ca0eed_tl4839-tests-d928990d5"]},"pr":null,"head":"d928990d5a3bad8a047d17b82e4ab8bb4a47bab6","verification":[{"status":"passed","summary":"対象pytest 100件合格、9.31秒"},{"status":"passed","summary":"フロント192件、typecheck、lint合格"},{"status":"passed","summary":"pre-commitのruff・mypy合格"},{"status":"not_run","summary":"専用DBでの実データ照合・削除確認、拡大回帰、prepushは独立ジョブの結果待ち"}]}