# Web dataset への追加と訂正

`BallPublisher(layout).publish(request)` は登録済みの入力を照合して
`data/ball_detection/web` に反映する。保存形式は [dataset](../../data/datasets/README.md)、
入力の準備は [注釈ワークフロー](../../../annotation/README.md) を参照。

- 通常の campaign では `PublishRequest` に固定 plan、product、digest 順の採用 receipt を渡す。
  現在の revision と seal、画像の根拠、採用判断を検証し、確認状態・注記・境界・全 track を保存する。
- 白紙入力では `VideoPublishRequest` に plan、出力、context digest 順の
  `SavedVideoAnnotation` を渡す。明示的に公開を選択した plan と全登録 camera の完成を要求する。
  最終 unknown と未処理の区別は [動画注釈](../../annotation/video/README.md) に従う。
- `ProductPlan` の `dataset_task` は `ball_detection`、`component` は `frames`。
  出力の版名は指定しない。`generation_policy` は `BallPublicationPolicy` を参照する。
  `source_splits` に収録ごとの train・val・test を指定するか、空の一覧と
  `source_partition` で seed と整数比を固定する。既存の収録の split 変更や、指定比を
  新規収録数で表せない分割は拒否する。元動画の登録では `recording_source_id(recording_id)`、
  通常の採用では収集元の canonical ID を使う。

保存済み Q90 JPEG は各 frame の範囲と hash、復号寸法を確認し、同じファイルシステム上で共有する。
prepared MP4 は元時刻と寸法を照合した後、Q90 JPEG を生成する。教師の重みや採点 mask は書き込まない。

## 公開と再開

共有の公開 lock 内で、同じ親ディレクトリの作業領域に既存ファイルをハードリンクし、
リンクした各ファイルの SHA-256 を照合する。追加分、`clips.jsonl`、`splits.json`、`hashes.json` を揃える。予定 digest を
注釈領域に不変保存してから、初回は上書き禁止の rename、追記時は atomic exchange で公開する。
中断時には同一要求を再送する。置き換えの前に止まり、その間に別の要求が追記されていた場合は、
現在のデータの上に作り直し、予定 digest を次の番号の記録（`dataset-2.json` など）へ保存する。公開後に receipt の保存だけが中断した場合は、公開した
clip と注釈、対象 JPEG shard の SHA-256 を照合して receipt と保護記録を復元する。
訂正を取り消して元の digest に戻った場合、完了済みの訂正要求の再適用は拒否する。

`PublicationReceipt.snapshot` は `WebPublication` への参照で、公開時の digest と
対象 clip を記録する。`published_web(layout, receipt.snapshot)` はその digest の現物を要求する。
注釈の訂正では現在の参照を `base_snapshot` に固定し、同じ context の新しい保存注釈を渡す。
複数 camera の訂正でも全 camera を指定し、変更のない camera はそのまま再利用する。
画像・時刻・収録・split を維持し、注釈と対応する hash を更新する。重複追加や区間の重なりは拒否する。
過去の注釈 revision と receipt は注釈領域に残る。
