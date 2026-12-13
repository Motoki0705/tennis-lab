[PR #4651](https://github.com/Motoki0705/tennis-lab/pull/4651) の実装・検証が完了しました。**PR 固有の失敗は0件**で、親の受入条件を満たしました。

| 検証 | 結果 |
|---|---|
| 関連 pytest | 1,284件合格、2件 skip |
| pre-commit | ruff・mypy 合格 |
| push 前規約テスト | 373件合格、406.63秒 |
| 実データ統計 | 3出自とも #4445 の記録と一致 |
| 全体 CI | PR 固有の失敗0件 |

[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49039846429) の失敗208件はすべて [main CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49039849006) の失敗209件に含まれます。収集エラーと PostgreSQL にも追加の失敗はありません。既存の `event_vlm` 収集エラーにより、全体の coverage は不完全です。

結果を PR 本文と[担当 Issue](https://github.com/Motoki0705/tennis-lab/issues/4570#issuecomment-7662344438) に記録しました。HEAD は維持し、追加の push は行っていません。#4643・#4630 への引継ぎは合意どおりです。追加の判断依頼はありません。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4651,"head":"5cea2497562a29c4a4e1f26c4ebc8c85e3a828e5","verification":[{"status":"passed","summary":"全体CI比較でPR固有の失敗0件。収集エラー・PostgreSQLを含め追加失敗なし。比較job終了値0"},{"status":"passed","summary":"関連pytest 1284件合格・2件skip、出力配置110件・Node 17件合格"},{"status":"passed","summary":"pre-commitのruff・mypy合格、push前規約373件合格、406.63秒"},{"status":"passed","summary":"HEADと同一srcツリーでWeb・TrackNet・Meijiのdigestおよび実データ統計が#4445の記録と一致"}]}