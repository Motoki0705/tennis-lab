# 確定仕様: AI注釈段（ボール2D + イベント、1クリップ1実行）

前回の指示（クリップごとにボールで1回、イベントで1回）は取り消します。人間と仕様を詰め、次のとおり確定しました。この指示書が正本です。作業ツリーに前のターンの未コミットの変更が残っています。必要なものだけ残し、不要なものは戻してください。

## 人間の決定（2026-12-09、原文の要旨）

- ボール、イベントのAI注釈は同一の実行で済ませる。クリップごとに2回行っていた実行を1回にする。
- D1: コートの向きやサーバー・レシーバーといった情報を用いて、どちらが勝ったかをAIに推論させる。人のスコアの勝者はCodexに渡さない。
- D2: 検証コマンドを渡す。
- D3: 書き込みは作業ディレクトリ内に限定する。
- D4: 実行者の個人設定や、リポジトリ内の開発者向け指示ファイルは、Codexに読み込ませない。
- D5: 根拠の文章の言語は英語にする（VLMの強化学習に使う可能性を残すため）。
- D6: 並列実行は3並列を既定にする。
- D7: 再構成の結果はCodexに渡さない。純粋に動画を見て、ボールの位置やイベントを検出・推論させる。
- D8: Codexの失敗、実行エラー、検証不合格のときは、Codexが途中まで生成したものを残し、それを使って自動リトライを1回だけ行う。2回目も失敗したら失敗として残し、人間が結果を確認して対応を決める。
- プロンプトには最大限の努力を促す文言を入れる（例: unknown のフレームを最小限にするよう努力する）。
- スキーマの説明文をMarkdownで作業ディレクトリに置く。冗長にせず、できるだけ簡潔に書く。
- 自動リトライは、新しいセッションで、途中の成果物を渡した状態で再開させる。
- 2回失敗したクリップがあっても、残りのクリップのAI注釈は最後まで進め、AI注釈の段の終わりで止まる。
- 人が確認したあとの操作は「同じコマンドの再実行で、残した途中結果から再挑戦」だけを用意する。

## 段の位置

`ball_2d/clip_NNN` と `ball_events/clip_NNN` の2段を、`ai_annotation/clip_NNN` の1段にまとめる。位置は `upstream_scenes` の後、`ball_3d/clip_NNN` の前。ほかの段の順序と、保存形式（`ai_annotation/ball_positions/clip_NNN.json`、`ai_annotation/ball_events/clip_NNN.json`）は変えない。

## コード

- `src/tennis_scene/match_pipeline/ai_annotation.py`（新規）: Codexの出力スキーマ、起動、検証、保存形式への変換、片付け、リトライ。
- `src/tennis_scene/match_pipeline/ai_annotation_prompt.md`（新規）: プロンプトの全文。
- `src/tennis_scene/match_pipeline/ai_annotation_schema.md`（新規）: スキーマの説明。
- `ball.py` と `events.py` は削除する。必要な検証と変換は `ai_annotation.py` へ移す。
- `--annotation-storage-mib` と、注釈システムの実行ルートの環境変数の束縛を削除する。`--annotation-parallel N`（既定3）を足す。
- 入口は `src/tasks/annotation` と `src/tasks/ball_detection/annotation` の注釈システムに依存しない（注釈システム自体は他の用途があるので削除しない）。
- 実装は最小限にする。入口のためだけの抽象を増やさない。README も新しい形に合わせて短くする。

## 作業ディレクトリ

```
.match_NNN-build/ai_annotation/
├── clip_000/                 Codexの作業ディレクトリ（-C）。成功したら消す。失敗したら残す
│   ├── prompt.md             渡したプロンプト
│   ├── SCHEMA.md             スキーマの説明
│   ├── schema.json           出力のJSON Schema（構造と語彙）
│   ├── input.json            映像から決められない事実
│   ├── check                 検証コマンド
│   ├── media/<camera>.mp4    クリップ動画のコピー
│   └── annotation.json       Codexが書く
├── clip_000.attempt-1.log.jsonl   Codexのイベントログ（作業ディレクトリの外）
├── clip_000.attempt-2.log.jsonl
└── clip_000.receipt.json          完了記録
```

ログと完了記録は、Codexが書き換えられないよう作業ディレクトリの外に置く。ファイル名は上と違ってもよいが、役割は変えない。

## Codexへの入力

渡すのは、プロンプト、`SCHEMA.md`、`schema.json`、`input.json`、動画、`check` だけ。校正、人物追跡、モデルの予測、一覧画像、他のクリップ、既存の注釈、人のスコアの勝者は渡さない。

### プロンプト

目的、入力の場所、出力の場所、努力を促す文言だけを書く。探索手順や道具の使い方は書かない。次を基に、同じ長さの範囲で整えてよい。

```
You are annotating one tennis point recorded by several synchronized fixed cameras.

Files in this directory:
- media/<camera>.mp4  the same point from each camera. Frame i is the same instant in every file.
- input.json          facts about this clip.
- SCHEMA.md           what every field of your answer means.
- schema.json         the JSON Schema of your answer.

Write annotation.json so that it conforms to schema.json. It contains:
1. the image position of the ball in play, for every frame of every camera;
2. the ball events of the point, the serve attempts, how the point ended, and which side won.
Judge only from the videos. Use the cameras together to resolve what a single view cannot.

Give this your full effort. Keep `unknown` to the minimum the evidence allows: before giving up on a
frame or a cause, look at native-resolution frames, the neighbouring frames and the other cameras.

Before you finish, run ./check and fix everything it reports.
```

### input.json

`clip`、`fps`、`num_frames`、`width`、`height`、`cameras`（カメラ名 → `media/<camera>.mp4`）、`players_per_side`。人のスコアの値は入れない。

### SCHEMA.md と schema.json

- `schema.json` は pydantic のモデルから生成し、構造と語彙（enum）だけを持つ。
- 用語の定義と規則は `SCHEMA.md` にだけ書く（二重管理しない）。簡潔に書く。内容は、ボールの状態6種類、基準カメラと near・far、イベントの種類と細分類、除外する接触、サーブ試行の並べ方、終了原因と詳細、勝者の表し方、文章は英語で書くこと。

## 出力スキーマ（annotation.json）

判断が必要な項目だけにする。

- `reference_camera`: near・far の基準にするカメラ。
- `ball`: カメラ名 → 行の配列。各カメラについてフレーム 0 から `num_frames - 1` までを順に1行ずつ。1行は `frame`、`state`、`xy`。
  - 座標あり: `observed`（この画像で直接見える）、`interpolated`（前後の observed の間を補間）、`estimated`（この画像では見えないが、軌道や他のカメラから推定。遮蔽を含む）
  - 座標なし: `out_of_frame`、`no_active_ball`、`unknown`
  - 座標は元の解像度の画素で、画像の内側に限る。
- `events`、`excluded_events`、`unlabelable`、`notes`: 現行の中間スキーマと同じ項目（`player_hint` は基準カメラから見た near・far）。
- `point_outcome`: `terminal_cause`、`cause_detail`、`undetermined_reason`、`deciding_contact_event_id`、`terminal_event_id`、`terminal_frame`、`confidence`、`rationale`、`evidence`、`serve_attempts` は現行と同じ。勝者は次の2項目にする。
  - `winner`: `server`、`receiver`、または `null`（決められない）
  - `winner_end`: 基準カメラから見た `near`、`far`、または `null`
  - `winner_team`、`winner_side`、`deciding_contact_side`、`winner_consistency` はCodexに書かせない。
- 文章の項目（`evidence`、`reason`、`rationale`、`notes` など）は英語。

## 親の後処理

1. Codexの終了を待つ。期限を過ぎたらプロセスグループを止める。終了後に残った子プロセスも止める。各試行の期限は、入口の共通の段期限と同じ値にする。
2. 実行の成否を判定する（終了値0、完了の記録が1つ、失敗の記録なし）。利用量をログから読む。
3. `annotation.json` を検証する。`check` と同じコードを使う。
   - スキーマに合う。
   - ボール: カメラの集合がクリップと一致。全フレームを順に1回ずつ。座標の有無が状態と合う。座標が画像の内側。
   - イベント: IDが一意。フレームが範囲内。細分類が種類に合う。参照先のイベントが存在する。
   - サーブ試行と終了原因: 現行の検証を引き継ぐ。
   - 勝者: サーブのイベントに `player_hint` があれば、`winner` と `winner_end` の関係がそれと合う。
   - 文章に絶対パスや記録の識別名を含まない。
   - 元の動画が実行の前後で変わっていない。
4. 保存形式へ変換して書く。
   - ボール: `frame`、`state`、`xy` 以外の行の項目は null。クリップの記録とモデル名を足す。
   - イベント: クリップID、fps、動画のハッシュ、モデル名、時刻換算などを足す。`reference_camera` は保存形式の `player_hint_camera` に入れる。
   - `winner_side` と `deciding_contact_side` は、Codexの near・far を、校正から得た基準カメラの位置でコート座標の符号に変換する。決め手の打球の側は、そのイベントの `player_hint` から求める。
   - `winner_team` は人のスコアの勝者。`winner_consistency` は親が決める。Codexの `winner` を、人のスコアのサーバーを使ってチームに直し、人のスコアの勝者と一致すれば `consistent`、食い違う場合と照合できない場合（`winner` が null）は `conflict`。
   - 人のスコアに確定した勝者が無いクリップは、現行の扱いを引き継ぎ、その扱いを報告する。
5. 成功したら、完了記録（Codexの出力、モデル、effort、利用量、所要、試行回数、入力のハッシュ）を書き、作業ディレクトリを消す。

## 失敗とリトライ

- 失敗は、Codexの異常終了、期限切れ、検証不合格のいずれか。
- 1回目が失敗したら、作業ディレクトリをそのまま残し、同じディレクトリで新しいCodexセッションを1回だけ起動する。プロンプトの末尾に、前回の失敗理由と `check` の結果、前回の成果物が残っていて使えることを短く足す。同じセッションの再開（`codex exec resume`）は使わない。
- 2回目も失敗したら、そのクリップを失敗として記録し、作業ディレクトリ（途中の `annotation.json` を含む）とログを残す。
- 3並列で残りのクリップは最後まで進める。全クリップの試行が終わった時点で、失敗したクリップが1つでもあれば、失敗したクリップの一覧と理由を表示して入口を止める。`ball_3d` 以降には進まない。部分採用や既定値での穴埋めはしない。
- 同じコマンドを再実行すると、完了したクリップは飛ばし、失敗したクリップは残した作業ディレクトリから再挑戦する（また最大2回）。それ以外の操作（白紙からのやり直し、人が直した出力の採用）は作らない。

## 実行環境

```
codex exec -m <model> -c model_reasoning_effort="<effort>" -c approval_policy="never" \
  -s workspace-write -C <作業ディレクトリ> --skip-git-repo-check \
  --ignore-user-config -c project_doc_max_bytes=0 --json - < prompt.md > <ログ>
```

- 残す指定は上のものだけ。モデルと effort は `worker-decision.toml` の値。
- 外すもの: 読み取りの隔離（Landlock）、専用のCodexホーム、スキル・子エージェント・常駐プロセス・ルールの個別の無効化、ネットワーク・一時領域・GPU・スレッド数の個別の指定、Codex固有の期限、資源予約、台帳、版管理、提示画像の証跡の照合。
- 環境変数は親のものを引き継ぐ。変更は1点だけで、`PATH` の先頭にパイプラインのPython環境を置く（`python` で NumPy と OpenCV が使えるように）。
- 独立したプロセスグループで起動する。
- 開始前に、`codex` と `ffmpeg` の存在、出力先の空き容量を確かめ、足りなければ理由を付けて止める。
- `check` は、親の検証と同じコードを呼ぶ実行ファイルにする。誤りの場所と理由を表示し、終了値で合否を返す。Codexのサンドボックス内（書き込みは作業ディレクトリだけ、ネットワークなし）で動くこと。

## 記録と再開

- `progress.json` に、クリップごとの状態、失敗理由、所要、モデル、effort、利用量、試行回数、ボールの状態の内訳、イベントの件数を残す。3並列でも記録が壊れないようにする。
- 完了の判定は、完了記録と、入力および2つの保存ファイルのハッシュの一致で行う。
- 試合の構築条件には、モデル、effort、Codexの実行ファイルのハッシュを引き続き含める。保存枠の値は外す。

## 検証

1. 合成データのテストで、成功、検証不合格からのリトライ成功、2回失敗で段の終わりに止まること、再実行での再挑戦、3並列での記録を確かめる（実際のCodexは起動しない）。
2. 実データの3クリップ（`clip_000`、`clip_001`、`clip_033`）で新しい段だけを実行する。1回目の通しで `upstream_scenes` まで完了した作業場所が使えるなら使ってよい。現在の `match_001` の同じクリップと比べ、次を報告する。
   - ボール: 状態の内訳、座標の差（画素）、三角測量が成立したフレーム数
   - イベント: 件数、フレームの差、種類と細分類の一致
   - 終了原因、サーブ試行、勝者の一致
   - クリップごとの所要、利用量、試行回数
3. 読み取りを制限しないので、Codexのログから、作業ディレクトリの外にある既存の注釈（`data/tennis_multiview/matches/match_001/` 配下の `ai_annotation/`、`human_annotation/`）を読んでいないことを確認して報告する。読んでいた場合は、その比較結果を根拠に使わず、親へ返す。
4. 元動画からの通しを1回実行し、完成した試合ディレクトリにロックファイルと参照されない世代が無いこと、目録とチェックサムの検証が通ることを確かめる。再構成だけで約1時間45分かかるので、通しは最後に1回で済むように進める。

実データでCodexを起動する前に、実装と合成テストが済んだ時点で一度 `needs_parent` で返す必要はありません。そのまま実データの検証まで進めてください。

## 併せて確認すること

- #4033 の作業者が見つけた `player_identity` 段の停止（Issueコメントに記載）が、今のHEADで解消しているかを確認する。
- 公開repoです。選手名・ペア名（`match.json` の `sides` の値を含む）、ホームディレクトリの絶対パスを、Issue・PR・コメント・ログの引用に書かない。
