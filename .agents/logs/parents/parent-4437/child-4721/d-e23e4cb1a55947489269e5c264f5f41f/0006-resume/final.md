承認済みの L01〜L49 と L-link を削除し、[検証結果を #4721 に記録](https://github.com/Motoki0705/tennis-lab/issues/4721#issuecomment-7671657813)して [PR #4730](https://github.com/Motoki0705/tennis-lab/pull/4730) に反映しました。

- 見かけの容量は約2.37 TB、E の空き増分は実測 **3,642,966,016 B**。
- 3 dataset の固定 digest と全1,250,861フレームの JPEG 範囲が一致。台帳再登録とタイマー復元も完了。
- 関連回帰は1,554件合格、8件スキップ。全体 CI は main と同じ209件が失敗し、PR 固有の失敗は0件。

Drive G01〜G12 の再照合とゴミ箱移動を独立ジョブで開始しました。移動結果と空き容量は未確認です。ゴミ箱は空にしません。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261213T115453Z_18dd0a130429_i4721-drive-trash-approved-g01-g12"]},"pr":4730,"head":"1ba8c01836b44bc027257e25ae06315277780868","verification":[{"status":"passed","summary":"L01〜L49の37066ファイルとL-linkの3件の不在を確認。Eの空き増分3642966016 B"},{"status":"passed","summary":"3 datasetの固定digest、6429ファイルのSHA-256、1250861フレームのJPEG範囲が一致。外部台帳再登録、pose・元注釈・1080p原資料の保持、timer復元を確認"},{"status":"passed","summary":"削除後の関連回帰1554件合格、8件スキップ、失敗・エラー0件。全体CI比較でPR固有の失敗0件"},{"status":"not_run","summary":"Drive G01〜G12のジョブ結果待ち。再開後に移動記録、保持対象、quotaを確認し、子IssueとPRを更新する"}]}