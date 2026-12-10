# 親からの追加文脈（#3784）

Issue本文が正です。以下は先行の子（#3782・#3783）で確定した事実と、この子で守ってほしい点です。

## 先行の子で確定した状態

- 試合入力は `data/tennis_multiview/matches/match_001/` にあります（`match.json`、`raw/`、`human_annotation/`、`ai_annotation/`、`evaluation/`、`clips/clip_NNN/{clip.json, media/}`）。配置の定義は `src/tennis_scene/match_layout.py` の `MatchLayout` です。
- AI注釈は `ai_annotation/ball_positions/clip_NNN.json` と `ai_annotation/ball_events/clip_NNN.json`（終了原因のAI推定を含む）。人のレビューは `human_annotation/point_outcome_review.json` で、終了原因は読み込み時に合成します（`src/tennis_scene/point_outcomes.py`）。確定版は保存しません。
- 評価用の参照は `evaluation/` にあります（`splits.json`、`player_identity.json`、`visual_hitters.json`）。再構成結果には入れません。
- 公開版・AI注釈の旧クリップIDと試合内IDの対応は `src/tennis_scene/analytics/ingest/published_clip.py` の1か所だけに明示してあります。この子で公開版の読み手を試合内のstoreへ切り替えたら、この対応付けは削除対象です。
- 移行前のWeb用DBの基準は、メインcheckoutの `.worktree-outputs/parent-3780-issue-3782-knowledge/web-baseline-retry/` にあります（`statistics.json`、`tables/` の14表、`SHA256SUMS`）。ハッシュ一覧は `knowledge/runs/run-match-input-migration/web-baseline-sha256.txt` です。69クリップ、統計3,412セル。
- #3783 の記録専用PR #3821（ブランチ `codex/parent-3780-issue-3783-knowledge`、`knowledge/runs/run-i3783-match-annotation-migration/`）は未マージです。その比較スクリプト（`compare_web.py`、`verify_web.sh`、`positioning_inputs.py`）を参考にしてよいですが、mainにあることを前提にせず、この子の記録は自分のrunディレクトリだけで再現できるようにしてください。

## DB照合で分かっていること

- 位置推定の入力ハッシュ（`player_position_samples.input_sha256`）は実装のコミットID（`match_sequence_runs.source_head`）を含むため、コミットごとに変わります。値の差ではありません。比較では、ハッシュの対応表を手で書き換えるのではなく、ハッシュを構成する入力を列挙し、変わった入力とバイト一致の入力を示してください。
- 終了原因のダイジェストとスコアのダイジェストは、入力の配置変更で値が変わっています（内容は一致）。
- #3783 のレビューで残った軽微な指摘のうち、この子に関係するもの: Web比較で `input_fingerprints` と `input_revision` を丸ごと除外せず、入力テーブルの有無・行の一覧・投影の版を項目単位で比較する。

## この子で特に守ること

1. 再構成結果は作り直さず移します。配列は選手IDを除いてバイト一致が受入条件です。取り込めない上流の成果物、または最新公開版に採用されていないのに下流が読んでいる成果物があれば、移す前に一覧と理由を `needs_parent` で返してください。
2. 旧版（V4・V5など最新以外の公開版）は後続の子で削除します。analytics の評価・監査・比較のうち、旧版のデータを読むものが残っています（例: `src/tennis_scene/analytics/player_observations/`、`analytics/comparison/`、`analytics/facts/`、`analytics/point_outcome/sequence/`、`analytics/ingest/v4_reader.py`）。それぞれについて、(a) 試合内のstoreと `evaluation/` だけで動くように切り替える、(b) 過去の一度限りの実験の再現手順であれば `src` から外して `knowledge/` に再現用として残す、のどちらかにしてください。最新の1系統に存在しないデータが無いと成立しない評価があれば、旧版を残す前提にせず、対象と必要なデータを `needs_parent` で返してください。
3. 静かな読み替えを残さないでください。旧配置のパスや旧IDを受け取ったら明示的に失敗させます。互換の読み込みは置きません。
4. 保存するJSON・スキーマ名・ID・パスに、版名・収録環境名・絶対パスを入れません。自由記述の項目も確認してください（#3783 ではイベント注釈の `notes` に旧版名が残り、レビューで指摘されました）。
5. 旧配置のデータは変更・移動・削除しません。新しく書くのは `match_001` の `clips/clip_NNN/scene/` などIssue本文で決めた場所だけです。ハードリンクで移す場合は、同じファイルシステム上であることと、旧側を変更しないことを確かめてください。
6. Webフロントエンド（`src/tennis_web/frontend`）は変更しません。変更が必要だと分かったら `needs_parent` で返してください。
7. #3783 のレビューで残った軽微な指摘のうち、余力があれば同じPRで対応してよいもの: ボール2Dの可視性（真偽値と文字列の混在）の解釈と未知値の拒否を単体テストで固定する。

## 進め方

- 公開リポジトリです。Issue・PR・コメント・コミット・記録に、選手名・ペア名（`match.json` の `sides` の値を含む）・メールアドレス・ホームディレクトリの絶対パスを書かないでください。パスはリポジトリ相対で書きます。
- 1分を超える検証は独立ジョブで実行してください。検証待ちを宣言した後は、結果を受け取るまで実装PRへpushしないでください（#3783 ではこれで修正ラウンドが失敗扱いになりました）。
- 記録専用PRの本文は1行目に `Refs #3784, #<実装PR番号>` を書き、実行証拠の文面に「未確認」「未実施」などの語を含めないでください（マージ前検査が未完了の報告として弾きます）。
