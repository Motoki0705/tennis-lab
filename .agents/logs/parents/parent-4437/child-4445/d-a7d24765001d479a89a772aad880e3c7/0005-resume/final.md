[PR #4537](https://github.com/Motoki0705/tennis-lab/pull/4537) を ready で公開し、検証結果を記録しました。検証済み HEAD は `da7d20ae5b093baf3997e7a7beed48ad4ccbaaed` です。

- Web・TrackNet・Meiji を E: に登録し、6,432 ファイルの SHA-256 がハッシュ一覧と一致しました。旧 1,800 clip・1,065,949 frame の新旧照合は差分 0 で、画像シャードは全件で inode を共有しています。
- 元注釈は Web 1,534 件（Drive の 500 件を含む）、TrackNet 95 件、Meiji 3cam 171 件すべてで旧 store の SHA-256 と一致しました。Meiji 4cam の 184,912 frame を 720p で取り込み、点種、範囲外座標 4,144 件、画面外申告 487 件、イベント、同期、split を確認しました。
- 追加テスト 19 件、push 前の規約テスト 281 件、ruff・mypy が通過しました。全体 CI は両 run で同じ 217 件の既存失敗・エラーがあり、PR 固有の失敗は **0 件**です。[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/48994302757)・[main CI](https://github.com/Motoki0705/tennis-lab/actions/runs/48995989658)

マージ後に続行指示を受けたら、main 上の採用コミットと E: の 3 dataset digest を照合します。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4537,"head":"da7d20ae5b093baf3997e7a7beed48ad4ccbaaed","verification":[{"status":"passed","summary":"3 datasetをE:に登録し、6,432ファイルのSHA-256がハッシュ一覧と一致。禁止フィールドの検出0件"},{"status":"passed","summary":"旧1,800 clipの全1,065,949 frameで差分0。画像シャード1,800本はinode共有。4cam JPEGの追加割当は26,592,759,808 B"},{"status":"passed","summary":"Web元注釈1,534件、TrackNet 95件、Meiji 3cam 171件が旧storeのSHA-256と一致。Meiji 4camの184,912 frameと元注釈、イベント、同期、splitを照合済み"},{"status":"passed","summary":"追加19件、prepush 281件、ruff・mypyが通過。PR CI 48994302757とmain CI 48995989658の既存失敗・エラー217件は同一で、PR固有の失敗0件"}]}