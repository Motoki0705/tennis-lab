Sol と Terra はともに初回で3クリップを公開し、統計の人レビュー待ちまで到達しました。入口の終了値は両方とも3です。コート向きは全クリップで基準実行と一致し、向き判定と公開3Dが同じボール注釈を使ったことをSHA-256で確認しました。 [比較動画向けの確定ファイル](https://github.com/Motoki0705/tennis-lab/issues/4181#issuecomment-7579171836)

| 実行 | 全体秒 | 観測秒 | 球3D有効フレーム（000 / 001 / 002） |
| --- | ---: | ---: | --- |
| 基準 | 10,267.922 | 3,196.629 | 263 / 541 / 972 |
| Sol | 8,213.765 | 3,122.748 | 263 / 540 / 972 |
| Terra | 7,939.754 | 3,003.240 | 263 / 540 / 976 |

#4126 を含む main を取り込み、実測と再現手順を `knowledge/` に記録しました。取り込み後の回帰18件と記録の検証が合格しました。実データの計測版は Sol `937a6f9f7`、Terra `d38c8d3bc` です。統合版 `3b9bf1118` は push 前の規約テスト中です。 [ドラフト PR #4193](https://github.com/Motoki0705/tennis-lab/pull/4193)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261210T075919Z_a6cf8bb1dcb6_i4181-prepush-3b9bf1118"]},"pr":4193,"head":"d38c8d3bc2e541b26cdc3517943e9e64953108bb","verification":[{"status":"passed","summary":"両モデルとも元動画から初回で3クリップを公開し、人の終了原因レビュー待ちで終了値3。コート向きは基準と全件一致し、公開3Dと向き判定の注釈SHA-256も全件一致"},{"status":"passed","summary":"実データ4種類×3クリップ×4視点の比較入力を照合。ボール位置とイベントの確定ファイルをIssueに記録"},{"status":"passed","summary":"#4126を含むmain取り込み後の回帰18件（111.81秒）とknowledge 944ノードの検証に合格"},{"status":"not_run","summary":"実測記録を含む統合版3b9bf1118d88d8ed477a7782a289952695439840のpush前規約テストは進行中。PR公開HEADはd38c8d3bc"}]}