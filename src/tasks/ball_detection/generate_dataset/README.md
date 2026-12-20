# 出自を選んでボールデータを生成する

[設定](../configs/generate_dataset.yaml) は一度に一つの入力を受け付けます。
下記の生成先は DATA root 配下の `ball_detection/<出自>`（`tracknet`、`meiji`、`web`、`tta`、`tthq`、`ball_yolo`、`latte_mv`）です。
入力・出力 root は Hydra の `paths` で指定します。既存 dataset の閲覧には生成作業は不要です。

```bash
.venv/bin/python -m src.tasks.ball_detection.scripts.generate_dataset ball_source@source=tracknet
.venv/bin/python -m src.tasks.ball_detection.scripts.generate_dataset ball_source@source=meiji source.root=tennis_multiview/matches/match_001
.venv/bin/python -m src.tasks.ball_detection.scripts.generate_dataset ball_source@source=web source.input=video source.request=chat_annotation/campaigns/example/scene-workflow/publication-request.json
.venv/bin/python -m src.tasks.ball_detection.scripts.generate_dataset ball_source@source=tthq  # tta・ball_yolo・latte_mv も同様
```

- TrackNet は `source.root` 直下の game ごとの JPEG と Label.csv を使います。
  元 JPEG、配布ラベルとイベントを保ち、公称 fps と game の分割は [設定](../configs/ball_source/tracknet.yaml) から取得します。
- Meiji は 4 camera の試合ディレクトリから元動画の hash、同期、位置とイベント、評価用 split を検査します。
  各 frame に点が記録された収録が対象です。注釈の時刻は記録がある場合だけ復号した時刻と照合します。
  3台収録を利用する場合は、登録済みの [Meiji dataset](../data/README.md#学習評価の選択) で `recording_kinds: [3cam]` を選びます。
- 卓球・テニスの外部公開データ（TTA、TTHQ、Ball-YOLO、LATTE-MV）は、DATA root 相対の `racket_sports_external/<名前>` に置いた原本を
  そのまま読みます。注釈の付いた frame をまとめて clip にし、復号した frame を高さ 720 以下へ縮小して保存します。
  clip の外に残る記録は `source.json` の `outside_clips` に入れます（[dataset の規約](../data/datasets/README.md)）。
  注釈は一度だけ読み、そのバイト列を解析・ハッシュします。probe した全動画（clip にならない Ball-YOLO の part も
  含む）は、probe 前の版（`file_version`）が全 clip の符号化後も同じでなければ、公開せずに止めます。
  配布物との対応、補正、split は各 [設定](../configs/ball_source/) と [出自ごとの変換](sources/external/) の docstring にあります。
  clip の切り方と保存した行の検査は読込と同じ関数で行います。公開前には、完成した dataset を開き、動画単位の照合（`check_videos()`）を
  行います。全ファイルの SHA-256 と全 JPEG の境界は、生成では確かめません。[検証 CLI](../data/datasets/README.md#読込と検証) で確かめます。
  原本の全階層を設定と照合し、読まない項目は設定の `unread` に理由とともに列挙します（`source.json` にも記録）。
  原本の root の下に、シンボリックリンクがあれば止めます（読込ディレクトリの中も含む）。
  `root`、`unread`、除外や subset など設定のパスは、正規化した相対 POSIX パス（`./`、`..`、`//`、末尾 `/` なし）だけを受け付けます。
  読込ディレクトリの中の `unread` は、出自が一覧で実際に読み飛ばした項目と一致しなければ止めます（読み飛ばすのは
  Ball-YOLO の動画・ラベルのディレクトリ直下だけです）。
  設定にないファイル・フォルダーや、原本の書き方から外れる値（JSON の重複キー、CSV の列の過不足や空行、番号の別表記など）があれば生成を止めます。
- Web は ARTIFACT root 相対で登録済みの公開要求を指定します。`source.input=review` は完了記録にある全 clip の採用済みレビュー、
  `source.input=video` は登録済み動画です。[公開と再開](publishing/README.md) の規約が適用されます。

Web 以外は未作成の出力先を要求します。生成・配布ともに、E: にだけ残る同名のアーカイブがあれば作成を拒否します。配布用に一部を取り出す場合は [配布 API](../data/distribution/README.md) を使います。
