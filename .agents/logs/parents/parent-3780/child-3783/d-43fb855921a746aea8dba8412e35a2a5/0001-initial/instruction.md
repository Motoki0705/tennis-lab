# 子 #3783 への追加の文脈

親が確認した事実と、このタスクで許可する範囲を渡す。進め方は任せる。

## 前段の成果

- 子 #3782 が試合単位の配置を定義した。配置の単一モジュールは `src/tennis_scene/match_layout.py`、人の作業のパッケージは `src/tennis_scene/human_annotation/`。`data/tennis_multiview/matches/match_001/` に `match.json`・`raw/`・`human_annotation/{sync,clips,score}.json`・`clips/clip_NNN/{clip.json,media/}` がある。
- 公開版・AI注釈の旧クリップIDと試合入力IDの対応は `src/tennis_scene/analytics/ingest/published_clip.py` に1か所で明示されている。このタスクでAI注釈の読み手を新配置へ切り替えた範囲は、その対応から外す。
- 移行前のWeb用DBの基準（統計と主要14表のエクスポート、ハッシュ）は記録PR #3796 の実行記録に保存先がある。このタスクでは基準を作り直さない。

## 確認済みの事実（既存のAI注釈、旧配置 `processed/meiji_4cam/` 配下）

- `dataset/videos/video_000/clip_000-068_ball_positions/`: ボール2D、69クリップ分のJSON。作成者の項目を持たない外部AIの成果。`*:Zone.Identifier` という付随ファイルが混在している（変換対象ではない）。
- `dataset/videos/video_000/clip_000-068_ball_positions_rev1/`: 修正版。`clip_012`・`clip_015`・`clip_026` の3クリップと `_review/`（修正時の素材）。
- `dataset/videos/video_000/clip_000-068_ball_events/`: 初版のイベント（別のAIによる913件）。引き継がない。
- `dataset/videos/video_000/clip_000-068_ball_events_v2/`: 13クラスの再注釈版。採用620件、除外293件、判定不能1885フレーム。これを引き継ぐ。
- `point_outcome_gt/`: 終了原因。AIの下書き（`terminal_cause_gt.draft.v1.json`）、確定版（`terminal_cause_gt.v1.json`・`terminal_cause_gt.v2.json`）、人のレビュー（`review_v2/terminal_cause_gt.review.v2.json`。69ポイント中37ポイントを人が確認）、サービス観測（`observations_v1/`）、レビュー用の画面と動画。
- 選手IDの参照正解と47/11/11の分割は、最新の公開版（`benchmarks/multiview-v6` のmanifestと `multiview-v6-identity`）にある。`benchmarks` は保管ディスクへのリンク。

件数は親の事前調査の値。変換前に自分で数え直し、食い違う場合は変換を始める前に報告する。

## 許可する範囲

- `data/tennis_multiview/matches/match_001/` 配下の `ai_annotation/`・`human_annotation/point_outcome_review.json`・`evaluation/` の新規作成。
- 既存の `data/` 配下のファイル（#3782 が作った `match_001` の既存ファイルを含む）の変更・移動・削除は範囲外。必要に見えても実行せず `needs_parent` で返す。
- 既存の共有DBコンテナ・ボリュームを変更しない。DBが要る検証は専用のコンテナ・ボリュームで行う。
- GPUは使わない。Codexなどの外部AIによる注釈の作り直しは行わない（変換のみ）。

## 分岐と停止条件

- ボール2D: まず現行の注釈経路（`ball_detection.method=gpt_annotation`）が出力・再読込する形式を確認し、既存69クリップの全項目がその形式で表せるかを調べる。表せない項目がある場合は、変換を実行する前に項目の一覧・件数・例を `needs_parent` で返す（人間に判断を仰ぐ）。全項目を表せる場合だけ変換へ進む。
- 終了原因: AIの推定と人のレビューから合成した結果が既存の確定版69ポイントと項目単位で一致しない場合、どちらの確定版（v1・v2）と何が違うかを示して `needs_parent` で返す。合成の規則を結果に合わせて調整しない。
- 変換の検証で不一致が1件でも出たら、該当ファイルを確定扱いにせず内容を報告する。
- 長いローカルコマンドは親CLIのローカルjobで起動してよい。

## 公開に関する注意

- 指示・報告・PR・Issueは公開repoに残る。選手やペアの名前、メールアドレス、ホームディレクトリの絶対パスを書かない。パスはrepo相対で書く。`match.json` の `sides` の値を引用しない。
- 変換スクリプトと実行記録は `knowledge/` の記録専用PRに分け、本文の先頭に `Refs #3783, #<実装PR>` を書く。実装PRは通常PRとし、UIを変えた場合はブラウザでの確認結果も本文に書く。
