`1ba8c01836b44bc027257e25ae06315277780868` に旧コードの撤去と README・knowledge の更新をコミットしました。ruff・mypy、関連テスト162件と114件（重複あり）、knowledge 978ノードの検査に合格しました。

**データは未削除です。** [ローカル棚卸し](https://github.com/Motoki0705/tennis-lab/issues/4721#issuecomment-7669442537)と[Drive・確認事項](https://github.com/Motoki0705/tennis-lab/issues/4721#issuecomment-7669442785)を投稿しました。

- ローカル削除候補は見かけ約2.37 TB、解放見込み約76.6 GBです。
- Drive 削除候補は約159 GB、空きは約4.26 TBです。
- 元注釈は全件照合済みです。新6資産の独立した完全複製は見つかっていません。
- 移行先のない別出自4件は保留しました。

現在は規約検査、関連回帰、実データUI検証の独立ジョブ待ちです。再開後に結果を確認し、成功後にpush・PR作成・CI起動を進め、削除判断を `needs_parent` で返します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261213T090909Z_93b09266d41b_i4721-prepush-1ba8c0183","20261213T090910Z_db67df85196e_i4721-regression-1ba8c0183","20261213T090910Z_a8ffa6efc68a_i4721-review-ui-1ba8c0183"]},"pr":null,"head":"1ba8c01836b44bc027257e25ae06315277780868","verification":[{"status":"passed","summary":"pre-commit ruff・mypy、対象別pytest 162件と114件（重複あり）、knowledge 978ノードの検査に合格"},{"status":"passed","summary":"元注釈Web 1534件・TrackNet 95件・Meiji 171件のSHA-256照合で不足0。実Webクリップ222フレームのヒントも一致"},{"status":"passed","summary":"ローカル・Drive棚卸しを子Issueに投稿。削除は親の確認待ち"},{"status":"not_run","summary":"push・PR・全体CI比較と、承認後の削除・全dataset再検証・解放容量実測は未実施"}]}