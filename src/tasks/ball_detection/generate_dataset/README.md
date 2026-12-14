# 出自を選んでボールデータを生成する

[設定](../configs/generate_dataset.yaml) は一度に一つの入力を受け付けます。
下記の生成先は DATA root 配下の `ball_detection/{tracknet,meiji,web}` です。
入力・出力 root は Hydra の `paths` で指定します。既存 dataset の閲覧には生成作業は不要です。

```bash
.venv/bin/python -m src.tasks.ball_detection.scripts.generate_dataset ball_source@source=tracknet
.venv/bin/python -m src.tasks.ball_detection.scripts.generate_dataset ball_source@source=meiji source.root=tennis_multiview/matches/match_001
.venv/bin/python -m src.tasks.ball_detection.scripts.generate_dataset ball_source@source=web source.input=video source.request=chat_annotation/campaigns/example/scene-workflow/publication-request.json
```

- TrackNet は `source.root` 直下の game ごとの JPEG と Label.csv を使います。
  元 JPEG、配布ラベルとイベントを保ち、公称 fps と game の分割は [設定](../configs/ball_source/tracknet.yaml) から取得します。
- Meiji は 4 camera の試合ディレクトリから元動画の hash、同期、位置とイベント、評価用 split を検査します。
  各 frame に点が記録された収録が対象です。注釈の時刻は記録がある場合だけ復号した時刻と照合します。
  3台収録を利用する場合は、登録済みの [Meiji dataset](../data/README.md#学習評価の選択) で `recording_kinds: [3cam]` を選びます。
- Web は ARTIFACT root 相対で登録済みの公開要求を指定します。`source.input=review` は完了記録にある全 clip の採用済みレビュー、
  `source.input=video` は登録済み動画です。[公開と再開](publishing/README.md) の規約が適用されます。

Web 以外は未作成の出力先を要求します。生成・配布ともに、E: にだけ残る同名のアーカイブがあれば作成を拒否します。配布用に一部を取り出す場合は [配布 API](../data/distribution/README.md) を使います。
